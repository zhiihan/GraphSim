// split_decomposition.cpp -- see split_decomposition.h
//
// Two independent algorithms that build the same unique tree:
//
// - Incremental follows E. Gioan, C. Paul, M. Tedder and D. Corneil, "Practical
//   and efficient split decomposition via graph-labelled trees",
//   arXiv:1104.3283.
// - EdgeTests cuts the graph wherever a search finds a split, then merges what
//   was cut too far.
//
// Both hand their pieces to assemble(), which numbers them in a fixed order.
//
// GPL-2.0-or-later, like the rest of GraphSim.

#include "core/split_decomposition.h"

#include <algorithm>
#include <cstdint>
#include <deque>
#include <numeric>
#include <stdexcept>

namespace {

using Ints = std::vector<int>;

/* A node before numbering. An entry below n is a qubit, any other a marker. */
struct Piece {
    SplitKind kind = SplitKind::single;
    Ints vertices;
    int center = -1;
    std::vector<std::pair<int, int>> prime_edges;
};

struct Pieces {
    std::vector<Piece> list;
    Ints partner;  // of each marker; indexed by marker
};

/* The vertices in lexicographic breadth-first order (LBFS), one connected
component after the other. */
struct Order {
    std::vector<Ints> components;  // each in LBFS order
    Ints rank;                     // position over all components
};

Order lbfs(const std::vector<Ints> &adj) {
    // Partition refinement: `at` holds the classes one after the other, and a
    // visited vertex moves its neighbors to the front of their class.
    const int n = (int)adj.size();
    Order out;
    Ints at(n), pos(n), cls(n, 0), start = {0}, size = {n}, moved = {0}, touched;
    std::iota(at.begin(), at.end(), 0);
    std::iota(pos.begin(), pos.end(), 0);
    std::vector<bool> seen(n, false);  // has an earlier neighbor
    for (int i = 0; i < n; i++) {
        const int v = at[i], c = cls[v];
        start[c]++;
        size[c]--;
        if (!seen[v]) out.components.emplace_back();
        out.components.back().push_back(v);
        for (int w : adj[v]) {
            if (pos[w] <= i) continue;
            seen[w] = true;
            const int d = cls[w], to = start[d] + moved[d];
            if (moved[d]++ == 0) touched.push_back(d);
            const int other = at[to];
            std::swap(at[to], at[pos[w]]);
            pos[other] = pos[w];
            pos[w] = to;
        }
        for (int d : touched) {
            const int k = moved[d];
            moved[d] = 0;
            if (k == size[d]) continue;
            const int e = (int)start.size();
            start.push_back(start[d]);
            size.push_back(k);
            moved.push_back(0);
            for (int j = start[d]; j < start[d] + k; j++) cls[at[j]] = e;
            start[d] += k;
            size[d] -= k;
        }
        touched.clear();
    }
    out.rank = pos;
    return out;
}

/* ------------------------------------------------------------------------
Incremental: Gioan, Paul, Tedder and Corneil.

The tree is kept rooted at the leaf of the first vertex. Every node owns some
markers, and each tree edge joins two of them, or a marker and a leaf (opp).
Leaves are numbered by vertex, markers from n up.

When x arrives with neighbors S, every end of a tree edge gets a state that
describes the leaves beyond it: perfect if S has exactly those that the end can
reach by an alternating path (the ones it stands for), empty if S has none,
mixed otherwise. The states decide where x goes (Theorem 4.14 of the paper).
Only the nodes on the smallest subtree that spans S are visited.

Prime nodes only grow, by merging, so a marker finds its node through a
union-find over nodes. LBFS order means that in a prime node only two markers can
be twins of x: a universal one, and the last one added (Lemma 5.8). */
class Incremental {
  public:
    explicit Incremental(int n) : n_(n), opp_(n, -1), node_(n, -1), pmark_(n, 0), dead_(n, 0), deg_(n, 0), pos_(n, 0), adj_(n) {}

    /* A connected component, in LBFS order. */
    void add_component(const Ints &order, const Ints &rank, const std::vector<Ints> &adj) {
        root_leaf_ = order[0];
        Ints s;
        for (size_t i = 1; i < order.size(); i++) {
            const int x = order[i];
            s.clear();
            for (int w : adj[x]) {
                if (rank[w] < rank[x]) s.push_back(w);
            }
            if (i == 1) {
                opp_[root_leaf_] = x;
                opp_[x] = root_leaf_;
            } else {
                insert(x, s);
            }
        }
    }

    Pieces pieces() {
        Pieces out;
        out.partner.assign(opp_.size(), -1);
        Ints index(nodes_.size(), -1);
        // A marker opposite a leaf is that qubit's place in the node.
        auto name = [this](int m) { return opp_[m] < n_ ? opp_[m] : m; };
        for (int m = n_; m < (int)opp_.size(); m++) {
            if (dead_[m]) continue;
            const int u = node_of(m);
            if (index[u] < 0) {
                index[u] = (int)out.list.size();
                out.list.emplace_back();
                out.list.back().kind = nodes_[u].kind;
                if (nodes_[u].kind == SplitKind::star) out.list.back().center = name(nodes_[u].center);
            }
            Piece &p = out.list[index[u]];
            p.vertices.push_back(name(m));
            if (opp_[m] >= n_) out.partner[m] = opp_[m];
            for (int k : adj_[m]) {
                if (!dead_[k] && m < k) p.prime_edges.emplace_back(name(m), name(k));
            }
        }
        // A component of two vertices has no node of its own.
        for (int v = 0; v < n_; v++) {
            if (opp_[v] > v && opp_[v] < n_) {
                Piece p;
                p.kind = SplitKind::clique;
                p.vertices = {v, opp_[v]};
                out.list.push_back(p);
            }
        }
        return out;
    }

  private:
    struct Node {
        SplitKind kind = SplitKind::prime;
        int root = -1;    // the marker toward the root leaf
        int center = -1;  // of a star
        int size = 0;     // number of markers
        int last = -1;    // of a prime node: the marker added last
        int universal = -1;  // of a prime node: adjacent to all others, or -1
        Ints markers;     // of a clique or star; a prime node has adj_ instead
        int up;           // union-find
        int weight = 1;
        // For the insertion with number `stamp`:
        int stamp = 0;
        int pending = 0;       // children in the subtree that are not perfect
        Ints kids;             // markers toward its children in the subtree
        Ints perfect;          // its perfect markers
        bool removed = false;  // left the subtree
    };

    int n_, root_leaf_ = -1, stamp_ = 0;
    // Per leaf or marker. A dead marker stays in the adjacency lists of others
    // until they are next read.
    Ints opp_, node_, pmark_;
    std::vector<char> dead_;
    Ints deg_, pos_;
    std::vector<Ints> adj_;
    std::vector<Node> nodes_;

    int find(int u) {
        while (nodes_[u].up != u) u = nodes_[u].up = nodes_[nodes_[u].up].up;
        return u;
    }
    int node_of(int marker) { return find(node_[marker]); }

    int new_marker(int node) {
        opp_.push_back(-1);
        node_.push_back(node);
        pmark_.push_back(0);
        dead_.push_back(0);
        deg_.push_back(0);
        pos_.push_back(0);
        adj_.emplace_back();
        return (int)opp_.size() - 1;
    }
    int new_node(SplitKind kind) {
        nodes_.emplace_back();
        nodes_.back().kind = kind;
        nodes_.back().up = (int)nodes_.size() - 1;
        return (int)nodes_.size() - 1;
    }
    void link(int a, int b) {
        opp_[a] = b;
        opp_[b] = a;
    }

    /* Markers of a clique or star. */
    void attach(int u, int m) {
        node_[m] = u;
        pos_[m] = (int)nodes_[u].markers.size();
        nodes_[u].markers.push_back(m);
        nodes_[u].size++;
    }
    void detach(int u, int m) {
        Ints &list = nodes_[u].markers;
        const int moved = list.back();
        list[pos_[m]] = moved;
        pos_[moved] = pos_[m];
        list.pop_back();
        nodes_[u].size--;
    }

    void set_perfect(int u, int m) {
        pmark_[m] = stamp_;
        nodes_[u].perfect.push_back(m);
    }
    bool is_perfect(int m) const { return pmark_[m] == stamp_; }

    /* Is the end opposite q perfect, given that every marker of u apart from q is
    perfect or empty? It is when the perfect ones are exactly q's neighbors
    (Remark 5.5). */
    bool opposite_is_perfect(int u, int q) {
        const Node &node = nodes_[u];
        const int k = (int)node.perfect.size() - (is_perfect(q) ? 1 : 0);
        if (node.kind == SplitKind::clique || node.center == q) return k == node.size - 1;
        if (node.kind == SplitKind::star) return k == 1 && is_perfect(node.center);
        if (deg_[q] != k) return false;
        drop_dead(adj_[q]);
        for (int m : adj_[q]) {
            if (!is_perfect(m)) return false;
        }
        return true;
    }
    void drop_dead(Ints &list) {
        list.erase(std::remove_if(list.begin(), list.end(), [this](int m) { return dead_[m] != 0; }), list.end());
    }

    /* Put x on the tree edge a - b, whose ends are both perfect or empty. x is
    joined to what a stands for if a is perfect, and the same for b. */
    void insert_on_edge(int x, int a, bool a_perfect, int b, bool b_perfect) {
        if (!a_perfect) {
            std::swap(a, b);
            std::swap(a_perfect, b_perfect);
        }
        const int na = a < n_ ? -1 : node_of(a), nb = b < n_ ? -1 : node_of(b);
        // The new node would be a clique, or a star centered toward b. If it can
        // merge with a neighbor, x joins that neighbor instead.
        if (b_perfect) {
            for (int u : {na, nb}) {
                if (u >= 0 && nodes_[u].kind == SplitKind::clique) return add_to_degenerate(u, x);
            }
        } else {
            if (na >= 0 && nodes_[na].kind == SplitKind::star && nodes_[na].center == a) return add_to_degenerate(na, x);
            if (nb >= 0 && nodes_[nb].kind == SplitKind::star && nodes_[nb].center != b) return add_to_degenerate(nb, x);
        }
        const bool a_is_child = a < n_ ? a != root_leaf_ : nodes_[na].root == a;
        const int u = new_node(b_perfect ? SplitKind::clique : SplitKind::star);
        const int ma = new_marker(u), mb = new_marker(u);
        attach(u, ma);
        attach(u, mb);
        link(ma, a);
        link(mb, b);
        nodes_[u].root = a_is_child ? mb : ma;
        if (!b_perfect) nodes_[u].center = mb;
        add_to_degenerate(u, x);
    }
    void add_to_degenerate(int u, int x) {
        const int m = new_marker(u);
        attach(u, m);
        link(m, x);
    }

    /* Add x to a prime node, joined to its perfect markers. */
    void add_to_prime(int u, int x) {
        const int m = new_marker(u);
        link(m, x);
        Node &node = nodes_[u];
        node.size++;
        node.last = m;
        node.universal = -1;
        for (int p : node.perfect) {
            adj_[p].push_back(m);
            deg_[p]++;
            if (deg_[p] == node.size - 1) node.universal = p;
        }
        adj_[m] = node.perfect;
        deg_[m] = (int)node.perfect.size();
        if (deg_[m] == node.size - 1) node.universal = m;
    }

    /* Move the markers `part` of a clique or star u to a new node, and join the
    two by a tree edge. Returns its ends: in u, and in the new node. */
    std::pair<int, int> split_off(int u, const Ints &part) {
        const int w = new_node(nodes_[u].kind);
        const int q = new_marker(u), r = new_marker(w);
        bool has_root = false, has_center = false;
        for (int m : part) {
            has_root = has_root || m == nodes_[u].root;
            has_center = has_center || m == nodes_[u].center;
            detach(u, m);
            attach(w, m);
        }
        attach(u, q);
        attach(w, r);
        link(q, r);
        nodes_[w].root = has_root ? nodes_[u].root : r;
        if (has_root) nodes_[u].root = q;
        if (nodes_[u].kind == SplitKind::star) {
            nodes_[w].center = has_center ? nodes_[u].center : r;
            if (has_center) nodes_[u].center = q;
        }
        return {q, r};
    }

    void visit(int u, Ints &subtree) {
        Node &node = nodes_[u];
        node.stamp = stamp_;
        node.pending = 0;
        node.kids.clear();
        node.perfect.clear();
        node.removed = false;
        subtree.push_back(u);
    }

    void insert(int x, const Ints &s) {
        stamp_++;
        if (s.size() == 1) return insert_on_edge(x, s[0], false, opp_[s[0]], true);
        if (opp_[root_leaf_] < n_) return insert_on_edge(x, s[0], true, s[1], true);

        Ints subtree;
        int top = spanning_subtree(s, subtree);
        top = remove_perfect(subtree, top);
        if (nodes_[top].pending == 0) {
            insert_at_node(x, top);
        } else {
            contract(x, subtree, top);
        }
    }

    /* The smallest subtree that spans the leaves s (Algorithm 4), with the states
    that are known from the leaves. Returns its top node. */
    int spanning_subtree(const Ints &s, Ints &subtree) {
        // Climb from all the leaves in turn, until the paths have met. Each path
        // is represented by the lower end of the next tree edge.
        bool root_in_s = false, reached_root = false;
        std::deque<int> queue;
        for (int leaf : s) {
            if (leaf == root_leaf_) root_in_s = true;
            else queue.push_back(leaf);
        }
        while (!queue.empty()) {
            if (queue.size() == 1 && !root_in_s && !reached_root) break;
            const int m = opp_[queue.front()];
            queue.pop_front();
            if (m == root_leaf_) {
                reached_root = true;
                continue;
            }
            const int u = node_of(m);
            if (nodes_[u].stamp != stamp_) {
                visit(u, subtree);
                queue.push_back(nodes_[u].root);
            }
            nodes_[u].kids.push_back(m);
        }
        int top = node_of(queue.empty() ? opp_[root_leaf_] : queue.front());
        // Drop the path above the node where the leaves really meet.
        while (!root_in_s && nodes_[top].kids.size() == 1) {
            nodes_[top].removed = true;
            top = node_of(opp_[nodes_[top].kids[0]]);
        }
        for (int u : subtree) {
            if (nodes_[u].removed) continue;
            for (int m : nodes_[u].kids) {
                if (opp_[m] < n_) set_perfect(u, m);
                else nodes_[u].pending++;
            }
        }
        if (root_in_s) set_perfect(top, nodes_[top].root);
        return top;
    }

    /* Remove the nodes beyond a perfect end (Algorithm 5): from the bottom up,
    then from the top down. Returns the new top. */
    int remove_perfect(const Ints &subtree, int top) {
        Ints ready;
        for (int u : subtree) {
            if (!nodes_[u].removed && nodes_[u].pending == 0 && u != top) ready.push_back(u);
        }
        while (!ready.empty()) {
            const int u = ready.back();
            ready.pop_back();
            if (!opposite_is_perfect(u, nodes_[u].root)) continue;
            nodes_[u].removed = true;
            const int r = opp_[nodes_[u].root], p = node_of(r);
            set_perfect(p, r);
            if (--nodes_[p].pending == 0 && p != top) ready.push_back(p);
        }
        while (nodes_[top].pending == 1) {
            int q = -1;
            for (int m : nodes_[top].kids) {
                if (!is_perfect(m)) q = m;
            }
            if (!opposite_is_perfect(top, q)) break;
            nodes_[top].removed = true;
            top = node_of(opp_[q]);
            set_perfect(top, nodes_[top].root);
        }
        return top;
    }

    /* All markers of u are perfect or empty: x joins u, or goes on one of its
    tree edges, or splits it. */
    void insert_at_node(int x, int u) {
        const Node &node = nodes_[u];
        if (node.kind == SplitKind::prime) {
            for (int q : {node.universal, node.last}) {
                if (q >= 0 && opposite_is_perfect(u, q)) return insert_on_edge(x, opp_[q], true, q, is_perfect(q));
            }
            return add_to_prime(u, x);
        }
        const int k = (int)node.perfect.size(), c = node.center;
        if (node.kind == SplitKind::clique) {
            if (k == node.size) return add_to_degenerate(u, x);
            if (k == node.size - 1) {
                int q = -1;
                for (int m : node.markers) {
                    if (!is_perfect(m)) q = m;
                }
                return insert_on_edge(x, opp_[q], true, q, false);
            }
        } else {
            if (opposite_is_perfect(u, c)) return insert_on_edge(x, opp_[c], true, c, is_perfect(c));
            if (k == 2 && is_perfect(c)) {
                const int q = node.perfect[0] == c ? node.perfect[1] : node.perfect[0];
                return insert_on_edge(x, opp_[q], true, q, true);
            }
        }
        const bool center_perfect = c >= 0 && is_perfect(c);
        const auto [q, r] = split_off(u, perfect_leaves(u));
        insert_on_edge(x, q, true, r, center_perfect);
    }

    /* The perfect markers of u apart from a star's center. */
    Ints perfect_leaves(int u) const {
        Ints out;
        for (int m : nodes_[u].perfect) {
            if (m != nodes_[u].center) out.push_back(m);
        }
        return out;
    }

    /* Every tree edge left in the subtree is mixed at both ends: together with x
    its nodes form one prime node. */
    void contract(int x, const Ints &subtree, int top) {
        Ints nodes;
        for (int u : subtree) {
            if (nodes_[u].removed) continue;
            const int w = nodes_[u].kind == SplitKind::prime ? u : clean(u, u == top);
            if (u == top) top = w;
            nodes.push_back(w);
        }
        // Join along the tree edges. The order is the paper's (Algorithm 9): below
        // stars centered at the root marker, then the nodes whose root marker has
        // one neighbor, then the rest.
        std::vector<char> joined(nodes.size(), 0), below_star(nodes.size(), 0);
        for (size_t j = 0; j < nodes.size(); j++) {
            if (nodes[j] == top) continue;
            const Node &above = nodes_[node_of(opp_[nodes_[nodes[j]].root])];
            below_star[j] = above.kind == SplitKind::star && above.center == above.root;
        }
        for (int u : nodes) {
            if (nodes_[u].kind != SplitKind::prime) make_explicit(u);
        }
        for (int phase = 0; phase < 3; phase++) {
            for (size_t j = nodes.size(); j-- > 0;) {
                const int u = nodes[j];
                if (u == top || joined[j]) continue;
                if (phase == 0 && !below_star[j]) continue;
                if (phase == 1 && deg_[nodes_[u].root] != 1) continue;
                join(opp_[nodes_[u].root], nodes_[u].root);
                joined[j] = 1;
            }
        }
        int size = 2, into = top;
        Ints perfect;
        for (int u : nodes) {
            size += nodes_[u].size - 2;
            for (int m : nodes_[u].perfect) {
                if (!dead_[m]) perfect.push_back(m);
            }
            if (nodes_[u].weight > nodes_[into].weight) into = u;
        }
        const int root = nodes_[top].root;
        for (int u : nodes) {
            if (u == into) continue;
            nodes_[u].up = into;
            nodes_[into].weight += nodes_[u].weight;
            Ints().swap(nodes_[u].kids);
            Ints().swap(nodes_[u].perfect);
        }
        nodes_[into].root = root;
        nodes_[into].size = size;
        nodes_[into].perfect = std::move(perfect);
        add_to_prime(into, x);
    }

    /* Split a clique or star of the mixed subtree so that at most one perfect and
    one empty marker are left beside the mixed ones (Definition 4.18). A perfect
    center counts as empty here. Returns the node that stays in the subtree. */
    int clean(int u, bool is_top) {
        Ints leaves = perfect_leaves(u);
        const int c = nodes_[u].center;
        const bool center_perfect = c >= 0 && is_perfect(c);
        if (leaves.size() > 1) {
            const int q = split_off(u, leaves).first;
            nodes_[u].perfect.clear();
            if (center_perfect) nodes_[u].perfect.push_back(c);
            set_perfect(u, q);
            leaves = {q};
        }
        const int mixed = nodes_[u].pending + (is_top ? 0 : 1);
        if (nodes_[u].size - (int)leaves.size() - mixed <= 1) return u;
        // There may be many empty markers, so move the others.
        Ints part = leaves;
        for (int m : nodes_[u].kids) {
            if (!is_perfect(m)) part.push_back(m);
        }
        if (!is_top) part.push_back(nodes_[u].root);
        const int r = split_off(u, part).second, w = node_[r];
        nodes_[w].perfect = leaves;
        if (center_perfect) set_perfect(w, r);
        return w;
    }

    /* Write out the edges of a clique or star, which is about to become part of a
    prime node. */
    void make_explicit(int u) {
        Node &node = nodes_[u];
        for (int m : node.markers) {
            if (node.kind == SplitKind::clique || m == node.center) {
                for (int k : node.markers) {
                    if (k != m) adj_[m].push_back(k);
                }
            } else {
                adj_[m].push_back(node.center);
            }
            deg_[m] = (int)adj_[m].size();
        }
        node.kind = SplitKind::prime;
        node.center = -1;
        Ints().swap(node.markers);
    }

    /* Remove the tree edge q - r: every neighbor of q is joined to every neighbor
    of r, and q and r go. */
    void join(int q, int r) {
        drop_dead(adj_[q]);
        drop_dead(adj_[r]);
        if (deg_[r] != 1) std::swap(q, r);
        if (deg_[r] == 1) {
            // r's one neighbor c takes over the neighbors of q. If q has more of
            // them than c, q takes the place of c instead.
            const int c = adj_[r][0];
            drop_dead(adj_[c]);
            if (deg_[c] - 1 < deg_[q]) {
                for (int m : adj_[c]) {
                    if (m == r) continue;
                    adj_[q].push_back(m);
                    adj_[m].push_back(q);
                    deg_[q]++;
                }
                const int u = node_of(c);
                if (nodes_[u].root == c) nodes_[u].root = q;
                node_[q] = u;
                link(q, opp_[c]);
                if (is_perfect(c)) set_perfect(u, q);
                for (int m : {c, r}) {
                    dead_[m] = 1;
                    Ints().swap(adj_[m]);
                }
                return;
            }
        }
        for (int a : adj_[q]) {
            deg_[a] += deg_[r] - 1;
            adj_[a].insert(adj_[a].end(), adj_[r].begin(), adj_[r].end());
        }
        for (int b : adj_[r]) {
            deg_[b] += deg_[q] - 1;
            adj_[b].insert(adj_[b].end(), adj_[q].begin(), adj_[q].end());
        }
        for (int m : {q, r}) {
            dead_[m] = 1;
            Ints().swap(adj_[m]);
        }
    }
};

/* ------------------------------------------------------------------------
EdgeTests: cut wherever there is a split.

A side of a split with its marker looks the same as that side with any one
vertex of the other side that has an edge across. So a piece is stored as a set
of vertices of the original graph, some of which stand in for a marker, and the
adjacency rows never change. */
class EdgeTests {
  public:
    explicit EdgeTests(const std::vector<Ints> &adj)
        : n_((int)adj.size()), words_(bits::words_for(adj.size())), rows_(adj.size(), Row(words_, 0)) {
        for (int v = 0; v < n_; v++) {
            for (int w : adj[v]) set(rows_[v], w);
        }
        out_.partner.assign(n_, -1);
    }

    void add_component(const Ints &vertices) {
        std::vector<Part> todo(1);
        for (int v : vertices) todo[0].members.push_back({v, v, v});
        while (!todo.empty()) {
            Part part = std::move(todo.back());
            todo.pop_back();
            Row all = mask(part);
            if (degenerate(part, all)) continue;
            int a, b;
            Row side;
            if (!find_split(part, all, a, b, side)) {
                add_prime(part, all);
                continue;
            }
            // side has a, the rest has b. b stands for the rest in the first
            // piece, and a stands for side in the second.
            const int m = (int)out_.partner.size();
            out_.partner.push_back(m + 1);
            out_.partner.push_back(m);
            Part first, second;
            for (const Member &v : part.members) (get(side, v.vertex) ? first : second).members.push_back(v);
            first.members.push_back({b, m, b});
            second.members.push_back({a, m + 1, a});
            todo.push_back(std::move(first));
            todo.push_back(std::move(second));
        }
    }

    Pieces pieces() {
        merge();
        return std::move(out_);
    }

  private:
    using Row = std::vector<uint64_t>;
    struct Member {
        int vertex, name;  // name: the vertex, or the marker it stands in for
        int group;         // no split separates members of one group
    };
    struct Part {
        std::vector<Member> members;
    };

    int n_;
    size_t words_;
    std::vector<Row> rows_;
    Pieces out_;

    static void set(Row &r, int v) { r[v >> 6] |= uint64_t(1) << (v & 63); }
    static bool get(const Row &r, int v) { return (r[v >> 6] >> (v & 63)) & 1; }
    Row mask(const Part &part) const {
        Row r(words_, 0);
        for (const Member &m : part.members) set(r, m.vertex);
        return r;
    }

    /* Record a clique or a star. */
    bool degenerate(const Part &part, const Row &all) {
        const size_t k = part.members.size();
        size_t full = 0, ones = 0;
        int center = -1;
        for (const Member &m : part.members) {
            size_t d = 0;
            for (size_t w = 0; w < words_; w++) d += bits::popcount(rows_[m.vertex][w] & all[w]);
            if (d == k - 1) {
                full++;
                center = m.name;
            } else if (d == 1) {
                ones++;
            }
        }
        if (full != k && !(full == 1 && ones == k - 1)) return false;
        Piece p;
        p.kind = full == k ? SplitKind::clique : SplitKind::star;
        if (p.kind == SplitKind::star) p.center = center;
        for (const Member &m : part.members) p.vertices.push_back(m.name);
        out_.list.push_back(std::move(p));
        return true;
    }

    void add_prime(const Part &part, const Row &all) {
        Piece p;
        Ints name(n_, -1);
        for (const Member &m : part.members) {
            p.vertices.push_back(m.name);
            name[m.vertex] = m.name;
        }
        for (const Member &m : part.members) {
            for (size_t w = 0; w < words_; w++) {
                for (uint64_t x = rows_[m.vertex][w] & all[w]; x; x &= x - 1) {
                    const int v = (int)(w * 64 + bits::lowest_bit(x));
                    if (m.vertex < v) p.prime_edges.emplace_back(m.name, name[v]);
                }
            }
        }
        p.kind = SplitKind::prime;
        out_.list.push_back(std::move(p));
    }

    /* Test edges that leave the group of the first member, which grows by one
    group for each edge that no split separates. */
    bool find_split(Part &part, const Row &all, int &a, int &b, Row &side) const {
        const int group = part.members[0].group;
        Row inside(words_, 0);
        for (const Member &m : part.members) {
            if (m.group == group) set(inside, m.vertex);
        }
        while (true) {
            a = -1;
            for (const Member &m : part.members) {
                if (m.group != group) continue;
                for (size_t w = 0; w < words_ && a < 0; w++) {
                    const uint64_t x = rows_[m.vertex][w] & all[w] & ~inside[w];
                    if (x) {
                        a = m.vertex;
                        b = (int)(w * 64 + bits::lowest_bit(x));
                    }
                }
                if (a >= 0) break;
            }
            if (a < 0) return false;  // one group left (a piece is connected)
            if (separate(all, a, b, side)) return true;
            int other = -1;
            for (const Member &m : part.members) {
                if (m.vertex == b) other = m.group;
            }
            for (Member &m : part.members) {
                if (m.group != other) continue;
                m.group = group;
                set(inside, m.vertex);
            }
        }
    }

    /* A split with a in `side` and b outside it, if there is one. With a and b
    fixed, (A, B) is a split when each u in A and v in B are joined exactly when u
    is joined to b and v to a. So for a pair where that fails, u in A forces v in
    A. A split is a set that is closed under these rules: not empty and not
    everything, apart from a and b. There is one unless the rules, as arrows
    between vertices, connect everything both ways. */
    bool separate(const Row &all, int a, int b, Row &side) const {
        Row rest = all;
        rest[a >> 6] &= ~(uint64_t(1) << (a & 63));
        rest[b >> 6] &= ~(uint64_t(1) << (b & 63));
        int start = 0;
        while (!get(rest, start)) start++;
        side = reach(rest, start, a, b);
        if (side != rest) {
            set(side, a);
            return true;
        }
        // Following the arrows backward is the same rule with a and b swapped.
        side = reach(rest, start, b, a);
        if (side == rest) return false;
        for (size_t w = 0; w < words_; w++) side[w] = rest[w] & ~side[w];
        set(side, a);
        return true;
    }
    Row reach(const Row &rest, int start, int a, int b) const {
        Row seen(words_, 0);
        Ints todo = {start};
        set(seen, start);
        while (!todo.empty()) {
            const int u = todo.back();
            todo.pop_back();
            const uint64_t with_a = get(rows_[u], b) ? ~uint64_t(0) : 0;
            for (size_t w = 0; w < words_; w++) {
                uint64_t x = (rows_[u][w] ^ (rows_[a][w] & with_a)) & rest[w] & ~seen[w];
                seen[w] |= x;
                for (; x; x &= x - 1) todo.push_back((int)(w * 64 + bits::lowest_bit(x)));
            }
        }
        return seen;
    }

    /* Undo the cuts that cross another split: those between two cliques, and
    those between the center of a star and a leaf of another. */
    void merge() {
        const size_t count = out_.list.size();
        Ints owner(out_.partner.size(), -1), up(count);
        std::iota(up.begin(), up.end(), 0);
        auto find = [&up](int u) {
            while (up[u] != u) u = up[u] = up[up[u]];
            return u;
        };
        for (size_t i = 0; i < count; i++) {
            for (int v : out_.list[i].vertices) owner[v] = (int)i;
        }
        std::vector<bool> gone(out_.partner.size(), false);
        for (int m = n_; m < (int)out_.partner.size(); m += 2) {
            const int w = m + 1;
            int i = find(owner[m]), j = find(owner[w]);
            Piece *p = &out_.list[i], *q = &out_.list[j];
            if (p->kind != q->kind || p->kind == SplitKind::prime) continue;
            if (p->kind == SplitKind::star && (p->center == m) == (q->center == w)) continue;
            const int center = p->center == m ? q->center : p->center;
            if (p->vertices.size() < q->vertices.size()) {
                std::swap(p, q);
                std::swap(i, j);
            }
            p->vertices.insert(p->vertices.end(), q->vertices.begin(), q->vertices.end());
            p->center = center;
            Ints().swap(q->vertices);
            up[j] = i;
            gone[m] = gone[w] = true;
        }
        std::vector<Piece> kept;
        for (Piece &p : out_.list) {
            if (p.vertices.empty()) continue;
            p.vertices.erase(std::remove_if(p.vertices.begin(), p.vertices.end(), [&gone](int v) { return gone[v]; }),
                             p.vertices.end());
            kept.push_back(std::move(p));
        }
        out_.list = std::move(kept);
    }
};

/* Order the nodes and number the markers, so that the result depends only on the
graph. */
SplitDecomposition assemble(size_t n, Pieces raw) {
    const size_t count = raw.list.size();
    Ints owner(std::max(raw.partner.size(), n), -1);
    for (size_t i = 0; i < count; i++) {
        for (int v : raw.list[i].vertices) owner[v] = (int)i;
    }
    SplitDecomposition out;
    out.num_qubits = n;
    // up[i]: the marker of node i toward the node of the smallest qubit.
    Ints up(count, -1), smallest(count, (int)n), name(owner.size(), -1), order;
    std::vector<Ints> down(count);  // markers toward the children
    std::vector<bool> done(count, false);
    std::iota(name.begin(), name.begin() + n, 0);
    for (size_t s = 0; s < n; s++) {
        if (done[owner[s]]) continue;
        order = {owner[s]};
        done[owner[s]] = true;
        for (size_t k = 0; k < order.size(); k++) {
            const int i = order[k];
            for (int v : raw.list[i].vertices) {
                if (v < (int)n) {
                    smallest[i] = std::min(smallest[i], v);
                } else if (v != up[i]) {
                    const int w = raw.partner[v];
                    up[owner[w]] = w;
                    done[owner[w]] = true;
                    down[i].push_back(v);
                    order.push_back(owner[w]);
                }
            }
        }
        for (size_t k = order.size(); k-- > 1;) {
            int &above = smallest[owner[raw.partner[up[order[k]]]]];
            above = std::min(above, smallest[order[k]]);
        }
        Ints stack = {owner[s]};
        while (!stack.empty()) {
            const int i = stack.back();
            stack.pop_back();
            if (up[i] >= 0) {
                const int m = (int)(n + 2 * out.marker_pairs.size());
                name[raw.partner[up[i]]] = m;
                name[up[i]] = m + 1;
                out.marker_pairs.emplace_back(m, m + 1);
            }
            std::sort(down[i].begin(), down[i].end(), [&](int a, int b) {
                return smallest[owner[raw.partner[a]]] > smallest[owner[raw.partner[b]]];
            });
            for (int v : down[i]) stack.push_back(owner[raw.partner[v]]);
            // The names of the markers below come later: keep the piece for now.
            out.nodes.emplace_back();
            out.nodes.back().kind = raw.list[i].kind;
            out.nodes.back().vertices.push_back(i);
        }
    }
    for (SplitNode &node : out.nodes) {
        const Piece &p = raw.list[node.vertices[0]];
        node.vertices.clear();
        for (int v : p.vertices) node.vertices.push_back(name[v]);
        std::sort(node.vertices.begin(), node.vertices.end());
        if (p.center >= 0) node.center = name[p.center];
        for (const auto &e : p.prime_edges) {
            const VertexIndex a = name[e.first], b = name[e.second];
            node.prime_edges.emplace_back(std::min(a, b), std::max(a, b));
        }
        std::sort(node.prime_edges.begin(), node.prime_edges.end());
    }
    return out;
}

/* A register in the graph state of n qubits, without edges yet. */
GraphRegister plus_states(size_t n) {
    GraphRegister gr(n);
    for (size_t v = 0; v < n; v++) gr.hadamard(v);
    return gr;
}

}  // namespace

SplitDecomposition split_decomposition(const GraphRegister &gr, SplitMethod method) {
    const size_t n = gr.num_qubits();
    std::vector<Ints> adj(n);
    for (size_t v = 0; v < n; v++) adj[v].assign(gr.vertices[v].neighbors.begin(), gr.vertices[v].neighbors.end());
    const Order order = lbfs(adj);
    Pieces out;
    auto run = [&](auto &algorithm, auto &&add) {
        for (const Ints &c : order.components) {
            if (c.size() > 1) add(c);
        }
        out = algorithm.pieces();
    };
    if (method == SplitMethod::incremental) {
        Incremental algorithm((int)n);
        run(algorithm, [&](const Ints &c) { algorithm.add_component(c, order.rank, adj); });
    } else {
        EdgeTests algorithm(adj);
        run(algorithm, [&](const Ints &c) { algorithm.add_component(c); });
    }
    for (const Ints &c : order.components) {
        if (c.size() > 1) continue;
        Piece p;
        p.vertices = c;
        out.list.push_back(p);
    }
    return assemble(n, std::move(out));
}

std::vector<std::pair<VertexIndex, VertexIndex>> SplitNode::edges() const {
    if (kind == SplitKind::prime) return prime_edges;
    std::vector<std::pair<VertexIndex, VertexIndex>> out;
    for (size_t i = 0; i < vertices.size(); i++) {
        for (size_t j = i + 1; j < vertices.size(); j++) {
            if (!center || vertices[i] == *center || vertices[j] == *center) out.emplace_back(vertices[i], vertices[j]);
        }
    }
    return out;
}

GraphRegister SplitNode::graph_register() const {
    GraphRegister gr = plus_states(vertices.size());
    auto index = [this](VertexIndex v) { return std::lower_bound(vertices.begin(), vertices.end(), v) - vertices.begin(); };
    for (const auto &e : edges()) gr.add_edge(index(e.first), index(e.second));
    return gr;
}

std::vector<std::set<VertexIndex>> SplitDecomposition::splits() const {
    // In preorder, the nodes below a marker pair are a run of nodes that starts at
    // the one with the pair's second marker.
    const size_t n = num_qubits, count = nodes.size();
    std::vector<size_t> node_of(n + 2 * marker_pairs.size());
    for (size_t i = 0; i < count; i++) {
        for (VertexIndex v : nodes[i].vertices) node_of[v] = i;
    }
    std::vector<size_t> end(count), first(count);
    for (size_t i = 0; i < count; i++) {
        end[i] = i + 1;
        first[i] = i;
    }
    for (size_t k = marker_pairs.size(); k-- > 0;) {
        const size_t above = node_of[marker_pairs[k].first], below = node_of[marker_pairs[k].second];
        end[above] = std::max(end[above], end[below]);
    }
    for (const auto &p : marker_pairs) first[node_of[p.second]] = first[node_of[p.first]];
    std::vector<std::set<VertexIndex>> out;
    for (const auto &p : marker_pairs) {
        const size_t below = node_of[p.second], root = first[below];
        std::set<VertexIndex> inside, outside;
        for (size_t i = root; i < end[root]; i++) {
            for (VertexIndex v : nodes[i].vertices) {
                if (v < n) (i >= below && i < end[below] ? inside : outside).insert(v);
            }
        }
        // The component's smallest qubit is outside: it is in the root node.
        out.push_back(inside.size() < outside.size() ? std::move(inside) : std::move(outside));
    }
    return out;
}

bool SplitDecomposition::is_distance_hereditary() const {
    return std::none_of(nodes.begin(), nodes.end(), [](const SplitNode &s) { return s.kind == SplitKind::prime; });
}

GraphRegister SplitDecomposition::recompose() const {
    const size_t n = num_qubits;
    std::vector<size_t> node_of(n + 2 * marker_pairs.size());
    std::vector<std::vector<VertexIndex>> prime_neighbors(node_of.size());
    for (size_t i = 0; i < nodes.size(); i++) {
        for (VertexIndex v : nodes[i].vertices) node_of[v] = i;
        for (const auto &e : nodes[i].prime_edges) {
            prime_neighbors[e.first].push_back(e.second);
            prime_neighbors[e.second].push_back(e.first);
        }
    }
    GraphRegister gr = plus_states(n);
    // Two qubits are joined when a path links them that takes one edge inside
    // each node it visits.
    for (VertexIndex s = 0; s < n; s++) {
        std::vector<VertexIndex> todo = {s};
        while (!todo.empty()) {
            const VertexIndex v = todo.back();
            todo.pop_back();
            auto step = [&](VertexIndex w) {
                if (w >= n) todo.push_back(n + ((w - n) ^ 1));
                else if (s < w) gr.add_edge(s, w);
            };
            const SplitNode &node = nodes[node_of[v]];
            if (node.kind == SplitKind::prime) {
                for (VertexIndex w : prime_neighbors[v]) step(w);
            } else if (node.center && *node.center != v) {
                step(*node.center);
            } else {
                for (VertexIndex w : node.vertices) {
                    if (w != v) step(w);
                }
            }
        }
    }
    return gr;
}

// neighborset.h

/*!\file
The adjacency row of one vertex: a sorted list while the vertex has few
neighbors, and a bitset once it has many.

A local complementation about v toggles every edge between two neighbors of v.
With sorted lists, neighbor u's row is merged with N(v), keeping the elements in
just one of the two. That reads and writes consecutive memory. With bitsets, u's
row is simply XORed with the bitset of N(v) (then bit u is cleared
again), so the whole operation is d = |N(v)| row XORs. That loop is plain word-wise XOR,
which compilers turn into SIMD instructions (SSE2/AVX on x86-64, NEON on ARM,
SIMD128 on WebAssembly built with -msimd128).

A bitset row costs n bits for n qubits, and a list 32 bits per neighbor. A row
becomes a bitset once its degree reaches n/256, where one XOR over the bitset is
cheaper than a merge, and goes back once its degree drops below n/1024. Large
sparse graphs therefore keep their memory use, and only the dense parts of a
graph switch over.

Both forms hold the same set and iterate in ascending order, so the
representation does not change any result.
*/

#ifndef NEIGHBORSET_H
#define NEIGHBORSET_H

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <iterator>
#include <vector>

#ifdef _MSC_VER
#include <intrin.h>
#endif

/*! All vertices in a graph state are numbered beginning with 0. */
typedef unsigned long VertexIndex;

namespace bits {

const size_t word_bits = 64;

inline size_t words_for(size_t n) { return (n + word_bits - 1) / word_bits; }

inline unsigned popcount(uint64_t x) {
#if (defined(__GNUC__) || defined(__clang__)) &&                             \
    (defined(__POPCNT__) || defined(__aarch64__) || defined(__wasm__))
    // A single instruction on these targets.
    return (unsigned)__builtin_popcountll(x);
#else
    // Baseline x86-64 has no popcount instruction (GCC would call a library
    // function, MSVC's __popcnt64 would fault on old CPUs). Shifts, masks and
    // adds also vectorize in the loop of xor_count.
    x = x - ((x >> 1) & 0x5555555555555555ULL);
    x = (x & 0x3333333333333333ULL) + ((x >> 2) & 0x3333333333333333ULL);
    x = (x + (x >> 4)) & 0x0F0F0F0F0F0F0F0FULL;
    x += x >> 8;
    x += x >> 16;
    x += x >> 32;
    return (unsigned)(x & 0x7F);
#endif
}

//! Index of the lowest set bit. x must not be 0.
inline unsigned lowest_bit(uint64_t x) {
#if defined(__GNUC__) || defined(__clang__)
    return (unsigned)__builtin_ctzll(x);
#else
    unsigned long i;
    _BitScanForward64(&i, x);
    return (unsigned)i;
#endif
}

//! a ^= b over n words, returning the number of set bits in the result.
/*! A plain loop over independent words: the compiler vectorizes it. */
inline size_t xor_count(uint64_t *a, const uint64_t *b, size_t n) {
    for (size_t i = 0; i < n; i++) a[i] ^= b[i];
    size_t c = 0;
    for (size_t i = 0; i < n; i++) c += popcount(a[i]);
    return c;
}

} // namespace bits

//! A set of vertex indices, stored as a sorted list or as a bitset.
class NeighborSet {
  public:
    /*! A row becomes a bitset when size * dense_ratio >= n, for n the
    number of qubits, and a list again when size * sparse_ratio < n. */
    static const size_t dense_ratio = 256;
    static const size_t sparse_ratio = 1024;

    NeighborSet() : count_(0), dense_(false) {}

    size_t size() const { return count_; }
    bool empty() const { return count_ == 0; }
    bool is_dense() const { return dense_; }

    bool contains(VertexIndex v) const {
        if (!dense_) {
            return std::binary_search(sparse_.begin(), sparse_.end(), (uint32_t)v);
        }
        size_t w = v / bits::word_bits;
        return w < bits_.size() && ((bits_[w] >> (v % bits::word_bits)) & 1);
    }
    size_t count(VertexIndex v) const { return contains(v) ? 1 : 0; }

    //! Add v. Returns whether it was new.
    bool insert(VertexIndex v) {
        if (!dense_) {
            auto i = std::lower_bound(sparse_.begin(), sparse_.end(), (uint32_t)v);
            if (i != sparse_.end() && *i == v) return false;
            sparse_.insert(i, (uint32_t)v);
            count_++;
            return true;
        }
        size_t w = v / bits::word_bits;
        if (w >= bits_.size()) bits_.resize(w + 1, 0);
        uint64_t m = uint64_t(1) << (v % bits::word_bits);
        if (bits_[w] & m) return false;
        bits_[w] |= m;
        count_++;
        return true;
    }

    //! Remove v. Returns the number of elements removed (0 or 1).
    size_t erase(VertexIndex v) {
        if (!dense_) {
            auto i = std::lower_bound(sparse_.begin(), sparse_.end(), (uint32_t)v);
            if (i == sparse_.end() || *i != v) return 0;
            sparse_.erase(i);
            count_--;
            return 1;
        }
        size_t w = v / bits::word_bits;
        if (w >= bits_.size()) return 0;
        uint64_t m = uint64_t(1) << (v % bits::word_bits);
        if (!(bits_[w] & m)) return 0;
        bits_[w] &= ~m;
        count_--;
        return 1;
    }

    //! Add v if absent, remove it if present.
    void toggle(VertexIndex v) {
        if (!erase(v)) insert(v);
    }

    //! XOR a bitset into this row, which must be a bitset of at least
    //! mask.size() words.
    void xor_bits(const std::vector<uint64_t> &mask) {
        size_t m = mask.size();
        size_t c = bits::xor_count(bits_.data(), mask.data(), m);
        for (size_t i = m; i < bits_.size(); i++) c += bits::popcount(bits_[i]);
        count_ = c;
    }

    //! Toggle every element of a sorted list except u in this row, which must
    //! be a list. scratch is working space, reused between calls.
    void xor_sorted(const std::vector<VertexIndex> &vs, VertexIndex u,
                    std::vector<uint32_t> &scratch) {
        scratch.clear();
        auto a = sparse_.begin(), a_end = sparse_.end();
        for (VertexIndex v : vs) {
            if (v == u) continue;
            while (a != a_end && *a < v) scratch.push_back(*a++);
            if (a != a_end && *a == v) {
                ++a;
            } else {
                scratch.push_back((uint32_t)v);
            }
        }
        scratch.insert(scratch.end(), a, a_end);
        sparse_.assign(scratch.begin(), scratch.end());
        count_ = sparse_.size();
    }

    //! Number of words in the bitset (0 for a list).
    size_t num_words() const { return bits_.size(); }

    //! Make this a bitset of at least the given number of words.
    void make_dense(size_t words) {
        if (!dense_) {
            bits_.assign(words, 0);
            for (VertexIndex v : sparse_) {
                bits_[v / bits::word_bits] |= uint64_t(1)
                                              << (v % bits::word_bits);
            }
            std::vector<uint32_t>().swap(sparse_);
            dense_ = true;
        } else if (bits_.size() < words) {
            bits_.resize(words, 0);
        }
    }

    //! Make this a sorted list.
    void make_sparse() {
        if (!dense_) return;
        std::vector<uint32_t> s;
        s.reserve(count_);
        for (VertexIndex v : *this) s.push_back((uint32_t)v);
        sparse_.swap(s);
        std::vector<uint64_t>().swap(bits_);
        dense_ = false;
    }

    //! Pick the form that suits the current size, for n qubits.
    void rebalance(size_t n) {
        if (!dense_ && count_ > 0 && count_ * dense_ratio >= n) {
            make_dense(bits::words_for(n));
        } else if (dense_ && count_ * sparse_ratio < n) {
            make_sparse();
        }
    }

    //! Iterates in ascending order.
    class const_iterator {
      public:
        typedef std::forward_iterator_tag iterator_category;
        typedef VertexIndex value_type;
        typedef std::ptrdiff_t difference_type;
        typedef const VertexIndex *pointer;
        typedef VertexIndex reference;

        const_iterator() : s_(nullptr), word_(0), cur_(0) {}

        VertexIndex operator*() const {
            if (!s_->dense_) return *it_;
            return (VertexIndex)(word_ * bits::word_bits +
                                 bits::lowest_bit(cur_));
        }
        const_iterator &operator++() {
            if (!s_->dense_) {
                ++it_;
            } else {
                cur_ &= cur_ - 1;
                skip_empty();
            }
            return *this;
        }
        const_iterator operator++(int) {
            const_iterator t = *this;
            ++*this;
            return t;
        }
        bool operator==(const const_iterator &o) const {
            if (!s_->dense_) return it_ == o.it_;
            return word_ == o.word_ && cur_ == o.cur_;
        }
        bool operator!=(const const_iterator &o) const { return !(*this == o); }

      private:
        friend class NeighborSet;
        const NeighborSet *s_;
        std::vector<uint32_t>::const_iterator it_;
        size_t word_;
        uint64_t cur_;

        void skip_empty() {
            while (cur_ == 0 && ++word_ < s_->bits_.size()) {
                cur_ = s_->bits_[word_];
            }
        }
    };

    const_iterator begin() const {
        const_iterator i;
        i.s_ = this;
        if (!dense_) {
            i.it_ = sparse_.begin();
        } else if (!bits_.empty()) {
            i.cur_ = bits_[0];
            i.skip_empty();
        }
        return i;
    }
    const_iterator end() const {
        const_iterator i;
        i.s_ = this;
        if (!dense_) {
            i.it_ = sparse_.end();
        } else {
            i.word_ = bits_.size();
        }
        return i;
    }

  private:
    std::vector<uint32_t> sparse_; //!< ascending; qubit indices fit 32 bits
    std::vector<uint64_t> bits_;
    size_t count_;
    bool dense_;
};

#endif // NEIGHBORSET_H

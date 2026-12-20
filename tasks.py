from invoke import task


@task
def clean(c):
    patterns = ["build", "**/*.pyc", "dist", "docs/build/"]
    for pattern in patterns:
        c.run(f"rm -rf {pattern}")


@task
def build(c):
    # Clear old builds first, so install finds exactly one wheel.
    c.run("rm -rf dist")
    c.run("uv build")


@task
def install(c):
    c.run("uv pip install dist/*.whl")


@task
def stubs(c):
    """Regenerate src/graphsim/_core.pyi from the installed module."""
    c.run("pybind11-stubgen graphsim._core -o build/stubs")
    c.run("cp build/stubs/graphsim/_core.pyi src/graphsim/_core.pyi")


@task
def test(c):
    c.run("pytest")


@task(clean)
def buildwheel(c):
    c.run("cibuildwheel --platform linux --output-dir dist")


@task(clean)
def docs(c, serve=False):
    c.run("sphinx-apidoc -o docs/api/ --module-first --force src/")

    # MacOS : compile with
    # clang++ -O3 -Wall -shared -std=c++14 -fPIC $(python3 -m pybind11 --includes) bindings.cpp graphsim.cpp loccliff.cpp stabilizer.cpp -o graphsim$(python3-config --extension-suffix)

    if serve:
        c.run("sphinx-autobuild --open-browser docs/ docs/build/")
    else:
        c.run("sphinx-build docs/ docs/build/")

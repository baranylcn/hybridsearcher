import subprocess
import sys
import textwrap

import pytest


def run(code: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, "-c", textwrap.dedent(code)],
        capture_output=True,
        text=True,
        check=False,
    )


def test_lexical_use_never_imports_heavy_dependencies():
    result = run(
        """
        import sys
        from hybridsearcher import searcher

        with searcher.HybridSearcher() as s:
            s.add_documents([{"id": "a", "text": "plain lexical search"}])
            assert s.search("lexical")[0].id == "a"
        heavy = {"numpy", "fastembed", "usearch", "onnxruntime"} & set(sys.modules)
        print(sorted(heavy))
        """
    )
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == "[]"


def test_vectors_without_numpy_give_an_install_hint():
    result = run(
        """
        import sys
        sys.modules["numpy"] = None
        from hybridsearcher import searcher
        from hybridsearcher.errors import MissingDependencyError

        with searcher.HybridSearcher() as s:
            try:
                s.add_documents([{"id": "a", "text": "x", "vector": [1, 2]}])
            except MissingDependencyError as error:
                print(error)
        """
    )
    assert result.returncode == 0, result.stderr
    assert "hybridsearcher[dense]" in result.stdout


def test_ann_without_usearch_gives_an_install_hint():
    pytest.importorskip("numpy")
    result = run(
        """
        import sys
        sys.modules["usearch"] = None
        from hybridsearcher import searcher
        from hybridsearcher.errors import MissingDependencyError

        with searcher.HybridSearcher(vector_index="ann") as s:
            s.add_documents([{"id": "a", "text": "x", "vector": [1, 2]}])
            try:
                s.search("x", query_vector=[1, 2], mode="dense")
            except MissingDependencyError as error:
                print(error)
        """
    )
    assert result.returncode == 0, result.stderr
    assert "hybridsearcher[ann]" in result.stdout

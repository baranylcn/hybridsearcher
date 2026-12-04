# Contributing

Thanks for taking a look. Bug reports, fixes, new languages, benchmarks and documentation
improvements are all welcome. For a small fix, open a pull request directly. For a new
feature or a change to behavior, open an issue first so we can agree on the shape before
you spend time on it.

There are no issue or pull request templates. Write what is useful, as much or as little as
the change needs. The sections below say what tends to be useful.

## Set up

Python 3.10 or newer and pip 25.1 or newer (for dependency groups):

```
git clone https://github.com/baranylcn/hybridsearcher
cd hybridsearcher
python -m venv .venv
.venv\Scripts\activate            # macOS and Linux: source .venv/bin/activate
python -m pip install --upgrade pip
pip install --group dev -e ".[all]"
```

## Checks

CI runs these four commands. Run them before you push; a pull request needs them green.

```
python -m ruff check src tests benchmarks examples
python -m ruff format --check src tests benchmarks examples
python -m pyright
python -m pytest tests
```

`python -m ruff format src tests benchmarks examples` fixes formatting for you.

CI also runs the tests on Linux, macOS and Windows, on Python 3.10 to 3.13, and once with
no optional dependencies installed. That last job guards a design rule: the core package
imports nothing beyond `snowballstemmer`. numpy, fastembed and usearch are imported lazily,
only when a feature needs them, and tests that need them start with
`pytest.importorskip("numpy")` or similar.

## How the code is laid out

[`docs/design.md`](docs/design.md) explains the structure and why it looks the way it does.
In short:

- `analysis/` turns text into index terms, per language. It is pure.
- `store.py` owns the SQLite file. SQLite is the single source of truth; everything else
  is derived from it.
- `lexical.py` and `vectors.py` are the two retrievers. They do not know each other.
- `fusion.py` combines their rankings. Only `searcher.py` imports all of them.

Tests mirror this: `tests/unit` for pure functions, `tests/integration` for the searcher
and the store. `tests/conftest.py` has a small fake embedder, so no test downloads a model.

## Adding or improving a language

Languages are registered in `src/hybridsearcher/analysis/languages.py`. A language is
analyzed by Snowball stemming, a fixed-length prefix, character bigrams, or plain
normalization. Changes here should come with numbers:

- If XQuAD covers the language, run `python benchmarks/quality.py --languages <code> en
  --no-dense` and say how the matching analyzer compares with the English one. For other
  languages, tell us what test data you used.
- If you choose between strategies, `benchmarks/turkish_analyzers.py` shows how such a
  comparison can be done. One dataset is thin evidence, so say what you tested on.
- Add tests for the new behavior in `tests/unit/test_languages.py` or
  `tests/unit/test_analyzer.py`.

## Benchmarks

Scripts live in `benchmarks/` and write their summaries to `benchmarks/results/`, which is
committed. Datasets and downloaded models are not. Every number in the README or in
`docs/design.md` should trace back to a file in `benchmarks/results/`. If you change
behavior that those numbers describe, regenerate them and say so in the pull request.

## Reporting a bug

What helps most:

- the hybridsearcher and Python versions and your operating system
- a snippet small enough to paste and run
- what you expected and what happened instead

For a search quality problem, a few example queries and the documents you expected to find
are worth more than a description.

## Code and tests

- Type hints on public functions. pyright runs in standard mode.
- Comments explain why, not what. If a choice came from a measurement, the comment or the
  design notes should say which.
- A new runtime dependency needs a discussion first. The core has one on purpose.
- A bug fix comes with a test that fails without it.

## Commits

Commits follow [Conventional Commits](https://www.conventionalcommits.org/) in a short
form: `type: summary`, with no scope.

```
feat: add retriever weights to hybrid fusion
fix: keep frequent terms in queries for syllable and bigram languages
docs: add fusion weight sweep results
```

- Types: `feat`, `fix`, `perf`, `refactor`, `docs`, `test`, `build`, `ci`, `style`, `chore`.
- Lowercase, imperative ("add", not "added"), no trailing period, around 72 characters.
- One concern per commit. The subject line is enough; put longer reasoning in the pull
  request or in a code comment.
- For `perf`, put the measured gain in the subject.

## Pull requests

- Keep them focused. Several small pull requests are easier to review than one large one.
- Say what changed and why. If it changes search results, say how you checked.
- Add a line under `[Unreleased]` in `CHANGELOG.md` for anything a user would notice.
- Update the README or `docs/design.md` when behavior they describe changes.

## What is out of scope

hybridsearcher is a search library, not a framework. Distributed search, a custom ANN
algorithm or embedding model, and RAG orchestration are not planned. If you are unsure
whether an idea fits, open an issue and ask.

## License

By contributing you agree that your contributions are licensed under the MIT License, the
same as the project.

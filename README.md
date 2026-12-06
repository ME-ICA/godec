# godec

Go Decomposition in Python, with wrappers for working with fMRI data.

[![Tox](https://github.com/ME-ICA/godec/actions/workflows/tox.yml/badge.svg)](https://github.com/ME-ICA/godec/actions/workflows/tox.yml)
[![Codecov](https://codecov.io/gh/ME-ICA/godec/branch/main/graph/badge.svg?token=GEKDT6R0B7)](https://codecov.io/gh/ME-ICA/godec)
[![Docs](https://github.com/ME-ICA/godec/actions/workflows/docs.yml/badge.svg)](https://me-ica.github.io/godec/)
[![SPEC 0](https://img.shields.io/badge/SPEC-0-green?labelColor=%23004811&color=%235CA038)](https://scientific-python.org/specs/spec-0000/)

GODEC splits a data matrix into three pieces:

- a **low-rank** piece, with the patterns that are shared across the whole matrix,
- a **sparse** piece, with a small number of large, isolated values, and
- a **noise** piece, with everything else.

## Installation

`godec` needs Python 3.13 or newer.

```bash
pip install git+https://github.com/ME-ICA/godec.git
```

## Usage

On an array:

```python
import numpy as np
from godec import godec_greedy_semisoft

data = np.random.default_rng(0).standard_normal((100, 20))
low_rank, sparse, reconstruction, noise, error = godec_greedy_semisoft(data, rank=2, rng=0)
```

On an fMRI scan, from the command line:

```bash
godec --data bold.nii.gz --mask mask.nii.gz --out-dir godec_results --ranks 2 4
```

See the [documentation](https://me-ica.github.io/godec/) for a plain-language explanation of the
method, worked examples, and a description of every function and output file.

## Development

```bash
pip install -e ".[all]"
tox                    # tests on every supported Python, lint, and docs
tox -e py313-min       # tests with the oldest supported dependencies
tox -e py313-latest    # tests with the dependency versions in uv.lock
```

`godec` follows [SPEC 0](https://scientific-python.org/specs/spec-0000/) for the versions of
Python and of its dependencies that it supports.

## Credits

The core code in this package is adapted from three sources:

- [andrewssobral/godec](https://github.com/andrewssobral/godec):
  A Python translation of the standard algorithm.
- [prantikk/me-ica](https://bitbucket.org/prantikk/me-ica/src/v3/meica.libs/godec.py):
  A Python translation of the greedy semi-soft algorithm, for multi-echo fMRI data.
- [Go Decomposition](https://sites.google.com/site/godecomposition/code):
  The original MATLAB code for the standard and greedy semi-soft algorithms.

## License

`godec` is distributed under the GNU Lesser General Public License, version 2.1
(see [LICENSE](LICENSE)).
The standard algorithm is adapted from code distributed under the MIT License
(see [LICENSES](LICENSES)).

# Changelog

All notable changes to this project will be documented in this file.

## [Unreleased]

## [0.4.0] - 2026-12-19

### Changed

- Keep scikit-learn at 1.9.0 to match the immutable published vectorizers;
  routine dependency updates now leave this model compatibility pin intact.
- Put `ethnicolr2` in maintenance mode and direct new models and features to
  `ethnicolr`.
- Requires Python 3.13 or later; 0.3.3 supported 3.11. Python 3.11 and 3.12
  users should stay on 0.3.3.
- Raises dependency floors (click 8.4.2, pandas 2.2.3, huggingface-hub
  1.27.0, pyarrow 18.0.0) and moves the pins to torch 2.15.0, joblib 1.6.0
  and tqdm 4.70.1.
- Every command-line tool reads, predicts and writes through one helper, and
  the unused `tqdm.pandas()` registration is gone. Their status messages
  changed with it: `census_ln` now prints `Writing output to out.csv`
  (was ``Saving output to file: `out.csv` ``) and, with `--verbose`,
  `Predictions saved to: out.csv` (was `Results saved to: out.csv`). The
  CSV output is unchanged.
- Gaurav Sood's email address is no longer in the author metadata.

### Fixed

- Predicting one name works on Apple Silicon under torch 2.16, which
  fails CPU LSTMs on a batch of one with "could not create a primitive"
  ([pytorch#210121](https://github.com/pytorch/pytorch/issues/210121)).
  A single row is now scored as two copies, which avoids that kernel
  without touching torch's process-wide backend settings. The torch pin
  stays at 2.15.0; this keeps a later move to 2.16 safe. A single name's
  probabilities can differ from 0.3.3 in the seventh decimal place (for
  example 0.7733225 to 0.7733227), from floating-point rounding in a
  batch of two.
- `census_ln` keeps each Census year's table separately. Two lookups for
  different years running at the same time could swap the shared table
  between columns and return a row mixing 2000 and 2010 percentages.
- `pred_fl_full_name` and the `pred_fl_full_name` command reject
  `full_name_col` given together with `lname_col` or `fname_col`. The
  function used the first and last name columns while the command reported
  the full-name column. A positional call such as
  `pred_fl_full_name(df, "last", "first")` also lands here: the second
  argument is `full_name_col`, so it scored the last name alone as a full
  name. Name the arguments: `lname_col="last", fname_col="first"`.

## [0.3.3] - 2026-08-17

### Changed

- Load model weights and vectorizers from the pinned `gojiberries/ethnicolr2`
  Hugging Face revision instead of bundling them in the wheel.
- Serialize the published vectorizers with the package's required scikit-learn
  version so model loading is warning-free and reproducible.
- Store the runtime Census lookup tables as typed Parquet and exclude raw
  research artifacts from the distribution.
- Preserve input rows with missing names while leaving their predictions null.

## [0.3.1] - 2025-12-12

### 🔧 Python 3.11+ Modernizations
- **Pathlib Migration**: Replaced all `os.path` usage with modern `pathlib.Path` throughout codebase
  - Updated file operations, permission handling, and path construction
  - Improved cross-platform compatibility and code readability
- **Pattern Matching**: Implemented Python 3.11+ `match/case` statements for census year selection
  - Better error messages for unsupported years (2000 and 2010 only)
  - More maintainable conditional logic
- **Built-in Generics**: Removed unnecessary `typing` imports for `dict`, `list`, `tuple`
  - Uses Python 3.11+ built-in generic types (`dict[str, Any]` vs `typing.Dict`)
  - Cleaner import statements and better performance

### 🛠️ Dependency Management
- **Deptry Integration**: Fixed all dependency analysis issues
  - Moved `numpy` to test dependencies (only used in tests)
  - Proper exclusion configuration for examples and development files
  - Package name mapping for tools with different import names

### 📚 Documentation
- **Examples Documentation**: Added `examples/README.md` with setup instructions
  - Clear documentation of external dependencies (`clean_names`, `ethnicolr`)
  - Usage examples and installation guidance

### 🧹 Code Quality
- **Import Cleanup**: Modernized import statements throughout codebase
- **Linting**: Fixed all ruff linting issues with complete pathlib migration
- **Error Handling**: Enhanced error messages with pattern matching improvements

## [0.3.0] - 2025-12-03

### 🚀 Major Features
- **High-Performance Caching**: Implemented module-level model caching with 103x speedup for repeated predictions
  - Thread-safe caching with locks and LRU eviction
  - Environment-based configuration (`ETHNICOLR_CACHE_ENABLED`, `ETHNICOLR_MAX_CACHED_MODELS`)
  - Cache management utilities (`clear_model_cache()`, `get_cache_info()`)

### ✨ Enhancements
- **Modernized CLI**: Migrated from argparse to Click for better user experience
  - Improved error messages and validation
  - Consistent parameter naming across all commands
  - Better help text and argument handling

### 🧪 Testing Excellence
- **Comprehensive Test Suite**: Added 74 new tests improving coverage from 52% to 62%
  - `test_failure_modes.py`: Model corruption and resource failure scenarios
  - `test_input_edge_cases.py`: Data validation boundary conditions
  - `test_cli_error_handling.py`: File system errors and invalid arguments
  - Production scenario testing: concurrency, memory constraints, cache behavior

### 🛠️ Developer Experience
- **Pre-commit Hooks**: Added automated code quality checks with ruff linting and formatting
- **Code Quality**: Fixed all linting issues and standardized formatting
- **CI Integration**: Pre-commit hooks match CI pipeline exactly

### 📈 Performance
- **103x Performance Improvement**: Cached model loading (0.621s → 0.006s)
- **Memory Efficiency**: Optimized model reuse and metadata caching
- **Concurrent Safety**: Thread-safe operations under high load

## [0.2.0] - 2025-11-27

### ⚠️ Breaking Changes
- **NumPy 2.x Compatibility**: Updated minimum NumPy version from `>=1.20.0,<2.0.0` to `>=1.25.2` to support NumPy 2.x
- **Python Version**: Constrained Python support to `>=3.11,<3.14` for better compatibility

### Fixed
- **Critical Dependency Issue**: Fixed PyPI package dependency resolution that was installing torch==2.7.0 instead of torch==2.8.0 ([#10](https://github.com/appeler/ethnicolr2/issues/10))
- **NumPy Compatibility**: Resolved `ModuleNotFoundError: No module named 'numpy.exceptions'` by updating to NumPy 2.x
- **Test Failures**: Fixed 29 failing tests caused by NumPy version incompatibility - all 35 tests now pass

### Improved
- **Modern Build System**: Fully migrated to uv-based dependency management
- **Documentation Complete Overhaul**:
  - Converted all documentation from reStructuredText to Markdown for better maintainability
  - Restructured documentation with best-in-class organization following Python library standards
  - Created modern landing page with feature grid and clear navigation
  - Added comprehensive user guides, API reference, and development documentation
  - Fixed broken links and improved navigation structure
- **Project Structure**: Moved tests from `ethnicolr2/tests/` to root `tests/` directory following Python conventions
- **Modern Dependency Management**: Fully embraced uv ecosystem, removed legacy pip compatibility files
- **Workflows**: Removed duplicate PyPI publishing workflow, kept modern trusted-publishing approach
- **Documentation Dependencies**: Enhanced with `sphinx-autodoc-typehints`, `myst-parser`, and `linkify-it-py`

### Technical Details
- **Environment Consistency**: Ensured all tools use consistent Python 3.13 environment
- **Dependency Cleanup**: Removed ReadTheDocs configuration as project uses GitHub Pages
- **Enhanced Sphinx Configuration**: Added MyST parser extensions for better Markdown support
- **Modern Lock File**: Updated `uv.lock` with correct torch==2.8.0 and numpy==2.3.5 dependencies

### Migration Notes
- **For End Users**: PyPI package now includes correct torch==2.8.0 and numpy>=2.3.5 dependencies
- **For Developers**: Project now uses `uv sync` for all dependency management
- **Upgrading**: `pip install --upgrade ethnicolr2` or `uv add ethnicolr2` for latest version

## [0.1.4] - 2025-09-03

### Added
- **Type Safety**: Comprehensive type hints added throughout entire codebase
- **Enhanced Error Handling**: Specific exception types (ValueError, TypeError) replace generic Exception
- **Improved Documentation**: Enhanced docstrings with Args/Returns/Raises sections
- **Input Validation**: Robust type and value checking with helpful error messages

### Improved
- **Developer Experience**: Better IDE support with comprehensive type annotations
- **Error Messages**: More specific and actionable error feedback for users
- **Code Maintainability**: Self-documenting code with clear type expectations
- **API Robustness**: Enhanced parameter validation across all functions

### Technical Details
- Added typing imports to all core modules (ethnicolr_class.py, models.py, dataset.py, utils.py)
- Enhanced lineToTensor method with type checking and better error handling
- Improved LSTM model with parameter validation and type safety
- Updated EthniDataset with comprehensive input validation
- Enhanced all prediction functions with type hints and error handling
- Backward compatible - no breaking changes to existing API

## [0.1.3] - 2024-08-29

### Improved
- **Test Coverage**: Dramatically improved test coverage from 83% to 92%
- **Comprehensive Validation Tests**: Added extensive tests for input validation and error handling
- **Bug Fix Verification**: Added tests to verify all v0.1.2 bug fixes and prevent regressions
- **CLI Testing**: Added command-line interface testing for all main functions
- **Edge Case Handling**: Added tests for empty dataframes, missing values, and data integrity
- **Code Quality**: Enhanced argument parsing with better flexibility and error messages

### Technical Details
- Added 24 new test cases covering critical functionality
- All major bug fixes from v0.1.2 now have dedicated regression tests
- Improved utils.py argument parsing with optional parameters
- Better test isolation and cleanup procedures

## [0.1.2] - 2024-08-29

### Fixed
- **Critical Bug Fix**: Fixed incorrect method reference in census prediction model (`pred_cen_ln_lstm.py`) that was causing it to use Florida model instead of census model
- **Runtime Error Fix**: Added missing `census_year` class variable initialization in `census_ln.py` to prevent AttributeError
- **Data Integrity Fix**: Removed `shuffle=True` from DataLoader during inference to maintain proper order correspondence between input and predictions
- **Input Validation**: Added comprehensive column validation in `pred_fl_full_name` method with clear error messages

### Improved
- **Modernized Dependencies**: Updated deprecated `pkg_resources` imports to use modern `importlib.resources` with backward compatibility fallback
- **Code Organization**: Created constants for model parameters (max name lengths, batch size, hidden size, num layers) to eliminate magic numbers
- **Documentation**: Fixed incorrect docstrings and CLI help text that referenced wrong models
- **Code Quality**: Applied black code formatting across the entire codebase

### Technical Details
- All models now correctly use their intended training data and parameters
- Input validation prevents runtime errors when columns are missing
- Resource loading is future-proof and compatible with modern Python versions
- Prediction order is now guaranteed to match input order

## [0.1.1] - Previous Release
- Initial release with basic functionality

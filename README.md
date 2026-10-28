# LLizard
**a LLE wizard**

LLizard is an offline desktop app for testing liquid–liquid equilibrium tie-lines. Paste from a spreadsheet, supply or fit an NRTL or UNIQUAC model, and copy the test results.

- **Gibbs–Duhem consistency** evaluates paired binary data against the model and the reported measurement uncertainties.
- **Phase stability** checks calculated ternary tie-lines for lower-energy alternatives and reports predicted binary miscibility gaps.

Read the [theory and user guide](docs/index.html) or open **Documentation** in the app. Use [LLE_plotter](https://github.com/Lemonexe/LLE_plotter) for ternary diagrams.

## Run from source

With [uv](https://docs.astral.sh/uv/) installed, run:

```sh
uv run python launch.py
```

Data, parameters and the latest fit are restored from a single per-user session cache. **Reset session** clears it.

## Develop and build

```sh
uv run pytest -q
uv run python scripts/build.py
```

Build on the target operating system. Launch `dist/LLizard/LLizard` on Linux or `dist/LLizard/LLizard.exe` on Windows and distribute the whole directory. Linux builds depend on system graphics libraries and glibc. The Windows build uses the same specification.

The `lle_consistency` package contains the scientific calculations. `llizard` contains the Qt interface, input validation, session recovery and report formatting. The numerical CLI commands `lle-consistency` and `lle-phase-stability` accept CSV tie-lines and JSON model parameters.

See [example provenance](examples/README.md) for the clipboard fixture and the synthetic verification data.

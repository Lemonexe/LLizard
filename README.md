# LLizard
**a LLE wizard**

LLizard is an offline desktop app for testing liquid–liquid equilibrium tie-lines. Paste from a spreadsheet, supply or fit an NRTL or UNIQUAC model, and copy the test results.

- **Gibbs–Duhem consistency** evaluates paired binary data against the model and the reported measurement uncertainties.
- **Phase stability** checks calculated ternary tie-lines for lower-energy alternatives and reports predicted binary miscibility gaps.
- **Tie-line correlations** fits Bachman, Othmer–Tobias and Hand equations to ternary measurements at each temperature. Explore the fitted lines and residual plots or copy the results without supplying an activity model.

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

## Scientific options

For [tie-line correlations](docs/index.html#correlations), choose the carrier, solute and solvent. LLizard can assign phases by enrichment or keep the carrier in a specified input phase. To reproduce the reference convention, select **Mass basis** for mass data or convert mole inputs with molar masses. Direct mole fits are also available. Try the [experimental water–phenol example](examples/README.md). High R² alone cannot establish experimental accuracy, thermodynamic consistency or phase stability.

The binary report uses the phase richer in component 1 as phase I. Enter uncertainties for the original columns. The reference decision uses κ = 3. The CLI option `--kappa` requests an additional sensitivity result.

The stability test accepts measured tie-lines by default. Choose `--input-mode calculated` to check model-calculated endpoints directly. The optional `--rounding` allowance is in absolute log-activity difference. Values above numerical tolerance but within the allowance remain unresolved. Supply expected edge behavior in pair order 12, 13, 23.

```sh
lle-phase-stability ties.csv model.json --output results/check \
  --input-mode calculated --expected miscible miscible partial
```

Each expectation may be `unknown`, `miscible` or `partial`. Optional model JSON entries such as `"expectations_by_T": {"310.15": ["unknown", "partial", "miscible"]}` override these defaults at a specific input temperature in kelvin. The JSON report includes the edge comparisons and tie-line diagnostics. The CSV contains the row results.

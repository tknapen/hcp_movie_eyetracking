import marimo

__generated_with = "0.10.0"
app = marimo.App(width="medium")


@app.cell
def _():
    import marimo as mo

    from hcpet.config import load_project_config

    return load_project_config, mo


@app.cell
def _(mo):
    mo.md(
        """
        # Gate-0 triage

        Cheap, network-free feasibility checks to run the moment the repo is cloned on
        the data server (see `docs/PLAN.md`, Stage 0a). Thin notebook: all logic lives in
        `hcpet.manifest` and `hcpet.deepmreye`.
        """
    )
    return


@app.cell
def _(load_project_config):
    config = load_project_config()
    hcp_root = config.paths.hcp_raw_root
    return config, hcp_root


@app.cell
def _(hcp_root):
    from hcpet.manifest import gate0_summary_triage

    summary = gate0_summary_triage(hcp_root)
    summary
    return gate0_summary_triage, summary


@app.cell
def _(mo, summary):
    mo.md(
        f"**{summary.height} HCP eyetrack summaries found.** "
        "If `eyefrac` is present, that column sizes the A+ / deepMReye training pool."
    )
    return


if __name__ == "__main__":
    app.run()

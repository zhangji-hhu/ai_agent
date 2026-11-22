use anyhow::{Context, anyhow};

use crate::gaia::model::{GaiaRow, HfResponse};

pub async fn load_gaia_level1() -> anyhow::Result<Vec<GaiaRow>> {
    let token = std::env::var("GAIA_TOKEN").context("GAIA_TOKEN is not set")?;
    let client = reqwest::Client::new();
    let response = client
        .get("https://datasets-server.huggingface.co/rows")
        .query(&[
            ("dataset", "gaia-benchmark/GAIA"),
            ("config", "2023_level1"),
            ("split", "validation"),
            ("offset", "0"),
            ("length", "2 0"),
        ])
        .bearer_auth(token)
        .send()
        .await
        .map_err(|error| anyhow!("Hugging Face request failed: {error:#}"))?
        .error_for_status()
        .map_err(|error| anyhow!("Hugging Face returned an unsuccessful status: {error}"))?
        .json::<HfResponse>()
        .await
        .context("Failed to parse Hugging Face dataset response")?;
    Ok(response.rows.into_iter().map(|r| r.row).collect())
}

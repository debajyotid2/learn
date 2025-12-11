# /// script
# requires-python = ">=3.8"
# dependencies = [
#     "marimo",
#     "faker==37.1.0",
#     "scipy==1.13.1",
#     "numpy==2.0.2",
#     "numba==0.60.0",
#     "polars==1.26.0",
#     "matplotlib==3.9.4",
#     "statsmodels",
#     "pandas==2.2.3",
# ]
# ///

import marimo

__generated_with = "0.12.6"
app = marimo.App(width="medium")


@app.cell
def _():
    from datetime import datetime, timedelta, timezone
    import numba
    import numpy as np
    import polars as pl
    import pandas as pd
    import scipy.special as spl
    import scipy.stats as st
    import matplotlib.pyplot as plt

    import random
    import time
    from faker import Faker

    import marimo as mo
    return (
        Faker,
        datetime,
        mo,
        np,
        numba,
        pd,
        pl,
        plt,
        random,
        spl,
        st,
        time,
        timedelta,
        timezone,
    )


@app.cell
def _(Faker, datetime, np, random, timedelta, timezone):
    def generate_log_line(*, 
                          faker: Faker, 
                          tz: timezone,
                          sleep: int, 
                          otime: datetime, 
                          rng: np.random.Generator, 
                          resources: list[str], 
                          user_agents: dict[str, float],
                          responses: dict[str, float],
                          verbs: dict[str, float]) -> str:
        """"""
        otime += timedelta(seconds=sleep) if sleep > 0 else timedelta(seconds=random.randint(30, 300))
        dt = otime.strftime('%d/%b/%Y:%H:%M:%S')

        ip, referer = faker.ipv4(), faker.uri()
        vrb = rng.choice(list(verbs.keys()), p=list(verbs.values()))

        uri = rng.choice(resources)
        if uri.find("apps") > 0:
            uri += str(rng.integers(1000, 10000))

        resp = rng.choice(list(responses.keys()), p=list(responses.values()))
        byt = int(rng.normal(5000, 50))
        useragent = rng.choice(list(user_agents.keys()), p=list(user_agents.values()))()
        latency = rng.lognormal(-3, 0.8) + 0.5 * rng.uniform()

        return f'{ip} - - [{dt} {tz}] "{vrb} {uri} HTTP/1.0" {resp} {byt} {latency:.3f} "{referer}" "{useragent}"'
    return (generate_log_line,)


@app.cell
def _():
    log_lines = 90_000
    sleep = 7 * 24 * 60 * 60 // log_lines     # Set interval for 7 days of log data
    return log_lines, sleep


@app.cell
def _(Faker, datetime, np, time):
    tz = datetime.now().strftime('%z')

    faker = Faker()

    timestr = time.strftime("%Y%m%d-%H%M%S")
    otime = datetime.now()

    responses = dict(zip(["200", "404", "500", "301", "403", "502"], 
                         [0.82, 0.04, 0.02, 0.04, 0.05, 0.03]))

    verbs = dict(zip(["GET", "POST", "DELETE", "PUT"], [0.6, 0.1, 0.1, 0.2]))

    resources = ["/list", "/wp-content", "/wp-admin", "/explore", "/search/tag/list", "/app/main/posts",
                 "/posts/posts/explore", "/apps/cart.jsp?appID="]

    user_agents = dict(zip([faker.firefox, faker.chrome, faker.safari, faker.internet_explorer, faker.opera],
                           [0.5, 0.3, 0.1, 0.05, 0.05]))

    rng = np.random.default_rng(seed=int(time.time()))
    return (
        faker,
        otime,
        resources,
        responses,
        rng,
        timestr,
        tz,
        user_agents,
        verbs,
    )


@app.cell
def _(
    faker,
    generate_log_line,
    log_lines,
    otime,
    pl,
    resources,
    responses,
    rng,
    sleep,
    tz,
    user_agents,
    verbs,
):
    log_data = pl.DataFrame(
        {
            "log": [generate_log_line(tz=tz, sleep=idx*sleep, otime=otime, faker=faker, rng=rng, 
                                     resources=resources, user_agents=user_agents, responses=responses, verbs=verbs) for idx in range(log_lines)]
        }
    )
    return (log_data,)


@app.cell
def _(log_data, pl):
    pattern = (
        r'^(\S+)'                   # IP address
        r' - [\S+]'                 
        r' \[([^\]]+)\]'            # timestamp
        r' "([A-Z]+)'               # HTTP request code
        r' ([^"]+)'                 # HTTP request resource
        r' HTTP/[^"]+"'          
        r' (\d{3})'                 # Status code (3 digits)
        r' (\S+)'                   # Response size
        r' (\S+)'                   # Latency
        r' "([^"]*)"'               # Referrer
        r' "([^"]*)"'               # User agent
    )
    metadata = log_data.with_columns([
        pl.col("log").str.extract(pattern, group_index=1).alias("ip"),
        pl.col("log").str.extract(pattern, group_index=2).str.to_datetime("%d/%b/%Y:%H:%M:%S ").alias("time"),
        pl.col("log").str.extract(pattern, group_index=3).alias("request_code"),
        pl.col("log").str.extract(pattern, group_index=4).alias("request_resource"),
        pl.col("log").str.extract(pattern, group_index=5).cast(pl.UInt16).alias("status"),
        pl.col("log").str.extract(pattern, group_index=6).cast(pl.UInt32).alias("size"),
        pl.col("log").str.extract(pattern, group_index=7).cast(pl.Float32).alias("latency"),
        pl.col("log").str.extract(pattern, group_index=8).alias("referer"),
        pl.col("log").str.extract(pattern, group_index=9).alias("agent"),
    ]).select(~pl.selectors.starts_with("log")).sort(by="time")
    return metadata, pattern


@app.cell
def _(metadata):
    metadata
    return


@app.cell
def _(metadata, pl):
    metadata.filter(pl.col("status") >= 400)
    return


@app.cell
def _(metadata, pl):
    log_latency = metadata.with_columns(pl.col("latency").log().alias("log_latency")).select(pl.col("log_latency"))
    return (log_latency,)


@app.cell
def _(log_latency):
    mean_log_latency, std_log_latency = log_latency.mean(), log_latency.std()
    return mean_log_latency, std_log_latency


@app.cell
def _(log_latency, mean_log_latency, pl, std_log_latency):
    anomaly = (log_latency.with_columns((pl.col("log_latency") > (mean_log_latency + std_log_latency))
                                           .alias("anomaly"))
                   .select("anomaly")
                   .to_series())
    return (anomaly,)


@app.cell
def _(anomaly, metadata):
    labeled_metadata = metadata.with_columns(anomaly)
    labeled_metadata
    return (labeled_metadata,)


@app.cell
def _(metadata, np, pl, spl):
    window_size, error_threshold = 20, 50
    error_df = (metadata.filter(pl.col("status") >= 400)
                        .group_by_dynamic("time", every="1h", period="1h", closed="left")
                        .agg(pl.col("status").count().alias("num_errors"))
              )
    error_df = error_df.with_columns(
        rolling_mean_num_errors=pl.col("num_errors").rolling_mean(window_size=window_size, min_samples=0),
        rolling_std_num_errors=pl.col("num_errors").rolling_std(window_size=window_size, min_samples=0),
    )
    error_df = error_df.with_columns((1 - 0.5 * (
        1 + spl.erf(
            (np.log(error_threshold) - pl.col("rolling_mean_num_errors") / 
            (np.sqrt(2) * pl.col("rolling_std_num_errors"))
        )
    ))).round(4).alias("prob_err_gt_thres"))
    error_df
    return error_df, error_threshold, window_size


@app.cell
def _(error_df, st):
    error_data = error_df["num_errors"].to_numpy()
    st.shapiro(error_data)
    return (error_data,)


@app.cell
def _(error_data):
    error_data
    return


@app.cell
def _(error_data, plt):
    plt.hist(error_data, bins=10)
    plt.show()
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""### GUVectorize""")
    return


@app.cell
def _():
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""## Handling missing data""")
    return


@app.cell
def _():
    return


app._unparsable_cell(
    r"""
    ## References

    1. Fake log generator ([link](https://github.com/mihkels/fake-log-generator))
    """,
    column=None, disabled=False, hide_code=True, name="_"
)


if __name__ == "__main__":
    app.run()

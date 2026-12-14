# Copyright 2021 ETH Zurich and the Tactics authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Cluster the transformation requests a round of episodes recorded, for the authoring step between rounds
(``docs/design/transformation-requests.md``): requests that share an example pair after canonicalization, up to the
names of arrays and symbols, are one candidate. Candidates come out most asked first (kernels, then episodes).

    python scripts/cluster_requests.py <run folder>... --out clusters.json

A request file is ``requests-<episode>@<kernel>.jsonl`` (quoted), one recorded request per line, anywhere under the
folders given.
"""

import argparse
import pathlib
from collections.abc import Iterator
from urllib.parse import unquote

import pydantic

from tactics.stages.canonicalize import Targets
from tactics.stages.requests import Asked, Cluster, Request, cluster_requests

#: The prefix of a request file's name, as the plugin route writes it.
PREFIX = "requests-"


def recorded(folders: list[pathlib.Path]) -> Iterator[Asked]:
    """Every request kept under ``folders``, with its episode and kernel from the file name."""
    for folder in folders:
        for path in sorted(folder.rglob(f"{PREFIX}*.jsonl")):
            episode, sep, kernel = unquote(path.stem.removeprefix(PREFIX)).rpartition("@")
            if not sep or not episode or not kernel:
                raise SystemExit(f"not a request file: {path} (want requests-<episode>@<kernel>.jsonl)")
            for line in path.read_text("utf-8").splitlines():
                if line.strip():
                    yield Asked(episode, kernel, Request.model_validate_json(line))


class AskedSummary(pydantic.BaseModel):
    """One request of a cluster: where it was asked, and what."""

    model_config = pydantic.ConfigDict(extra="forbid", frozen=True)

    episode: str
    kernel: str
    name: str
    description: str


class ClusterSummary(pydantic.BaseModel):
    """A cluster of requests as the script writes it."""

    model_config = pydantic.ConfigDict(extra="forbid", frozen=True)

    kernels: list[str]
    episodes: int
    requests: list[AskedSummary]
    failed_examples: list[list[str]]


#: The script's output file.
SUMMARIES: pydantic.TypeAdapter[list[ClusterSummary]] = pydantic.TypeAdapter(list[ClusterSummary])


def summary(cluster: Cluster) -> ClusterSummary:
    return ClusterSummary(
        kernels=sorted(cluster.kernels),
        episodes=len(cluster.episodes),
        requests=[
            AskedSummary(episode=a.episode, kernel=a.kernel, name=a.request.name, description=a.request.description)
            for a in cluster.asked
        ],
        failed_examples=[list(failure) for failure in cluster.failed],
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("folders", nargs="+", type=pathlib.Path)
    parser.add_argument("--out", type=pathlib.Path, required=True)
    args = parser.parse_args()
    clusters = cluster_requests(recorded(args.folders), Targets())
    args.out.write_text(SUMMARIES.dump_json([summary(c) for c in clusters], indent=2).decode() + "\n")
    print(f"{sum(len(c.asked) for c in clusters)} requests in {len(clusters)} clusters -> {args.out}")


if __name__ == "__main__":
    main()

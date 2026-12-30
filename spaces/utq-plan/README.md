---
title: UTQ Plan
sdk: gradio
sdk_version: 5.49.1
app_file: app.py
suggested_hardware: cpu-basic
license: apache-2.0
pinned: false
---

# UTQ Plan

Estimate resident memory, KV reserve and active weight bytes per token with
`utq plan`. Planning runs on CPU. It reads headers only, loads no weights
and never executes remote code. Active bytes estimate decode traffic. They
do not predict throughput.

## Choose a source

- **Reference preset** works offline. The two dense and two sparse geometries
  use synthetic BF16 headers. Use actual checkpoint headers before conversion.
- **Hub repository** takes a public `owner/repo` and an optional branch, tag
  or commit. The planner reads the config, index and safetensors headers at
  one commit. It caches metadata for five minutes and failed lookups for one
  minute. The config, index and combined shard headers are limited to 8 MiB,
  32 MiB and 64 MiB respectively. Do not enter credentials.
- **JSON headers** works offline. Paste or upload `config.json` and
  `model.safetensors.index.json`, plus a safetensors header for one shard or
  a JSON object mapping each shard basename to its header. The combined limit
  is 8 MiB. Each tensor needs a `dtype` and `shape`. Offsets are optional.
  Without headers, the planner estimates standard unquantized decoder shapes
  from the config and index, assuming BF16 if the config omits precision.
  Other layouts require explicit headers.

## Plan and export

Choose a resident budget in GiB, an average precision in bits per weight
(bpw), or device memory per rank with context and KV settings. For a
comparison, enter up to eight comma-separated targets and choose the unit.

The default profile allocates by layer. The experimental `quality`, `balanced`
and `speed` profiles default to projection granularity. They respectively
prioritize sensitive projections, account for active traffic, or use the
minimum allowed precision. These estimates do not measure accuracy.

On the hosted CPU, explicit projection plans support up to 256 projections
and four targets. With automatic granularity, `quality` and `balanced` switch
to layer allocation above either limit. The planner stops after 20 seconds.
For larger projection plans, run `utq plan` locally.

Select **Create plan**. For multiple targets, choose one to export.
The **Convert** tab gives a local command and a TOML plan. Save the TOML
under the filename in the command. For local sources, place the matching
checkpoint at the path shown. UTQ checks the directory name against the plan.
The **JSON** tab provides the same allocation as `utq.plan.v1`. Conversion
runs separately on your hardware.

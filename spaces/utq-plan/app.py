# SPDX-License-Identifier: Apache-2.0
"""Gradio interface for the header-only planner."""
from __future__ import annotations

import json
import zlib
from html import escape

import planner

SOURCES = [("Reference preset", "preset"), ("Hub repository", "hub"), ("JSON headers", "headers")]
OUTPUTS = ("summary", "command", "toml", "json")


def _run(values):
    source = values["source"]
    args = {"source": source}
    if source == "preset":
        args["preset"] = values["preset"]
    elif source == "hub":
        args.update(repo_id=values["repo_id"], revision=values["revision"] or "")
    elif source == "headers":
        for key in ("config_json", "index_json", "headers_json"):
            text, upload = values[key], values[key + "_upload"]
            if upload is not None and text:
                raise ValueError("For each JSON input, either paste text or upload a file.")
            args[key] = upload if upload is not None else text or ""
    mode = values["budget"]
    if mode not in planner.BUDGETS:
        raise ValueError("Select a budget.")
    if mode == "targets":
        args.update(targets=values["targets"], targets_mode=values["targets_mode"])
    else:
        args[mode] = values["amount"]
    if mode == "device_memory_gib":
        for key in ("max_model_len", "tensor_parallel_size", "kv_cache_dtype", "gpu_memory_utilization", "reserve_gib"):
            args[key] = values[key]
    else:
        args.update(kv_gib=values["kv_gib"], fixed_overhead_gib=values["fixed_overhead_gib"])
    for key in ("plan_profile", "scope", "granularity", "min_bpw", "max_bpw", "embed_bpw", "lm_head_bpw"):
        args[key] = values[key]
    return planner.plan(**args)


def _select(exports, label):
    return tuple(json.loads(zlib.decompress(exports[label])))


def build_app():
    import gradio as gr

    fields = {}

    def calculate(*inputs):
        try:
            result = _run(dict(zip(fields, inputs)))
        except (ValueError, RuntimeError) as exc:
            raise gr.Error(escape(str(exc)[:500])) from None
        except (KeyError, TypeError, AttributeError, OSError, ArithmeticError, IndexError):
            raise gr.Error("Cannot read this checkpoint. Check the config, index and tensor shapes.") from None
        exports = result.get("exports", {"Plan": result})
        first = next(iter(exports))
        selector = gr.Dropdown(choices=list(exports), value=first, visible="exports" in result)
        state = {label: zlib.compress(json.dumps([item[key] for key in OUTPUTS]).encode(), level=1)
                 for label, item in exports.items()}
        return state, result.get("comparison", ""), selector, *(exports[first][key] for key in OUTPUTS)

    def show_source(source):
        return tuple(gr.Group(visible=source == key) for _, key in SOURCES)

    def show_budget(mode):
        return (gr.Number(label=mode, visible=mode != "targets"),
                gr.Group(visible=mode == "targets"), gr.Group(visible=mode == "device_memory_gib"),
                gr.Group(visible=mode != "device_memory_gib"))

    with gr.Blocks(title="UTQ Plan", analytics_enabled=False, delete_cache=(3600, 3600)) as app:
        gr.Markdown("# UTQ Plan\nEstimate memory and active bytes per token from checkpoint headers. "
                    "No weights are loaded. Start with a reference preset to plan offline.")
        with gr.Row():
            with gr.Column():
                fields["source"] = gr.Radio(SOURCES, value="preset", label="Source")
                with gr.Group() as preset_group:
                    fields["preset"] = gr.Dropdown(list(planner.PRESETS), value="Dense 8B", label="Reference geometry")
                with gr.Group(visible=False) as hub_group:
                    fields["repo_id"] = gr.Textbox(label="Public Hub ID", placeholder="owner/repo")
                    fields["revision"] = gr.Textbox(label="Revision (optional)", placeholder="main")
                with gr.Group(visible=False) as headers_group:
                    gr.Markdown("Paste or upload each JSON document. Combined limit 8 MiB. "
                                "Omit headers only for standard shapes with known dimensions.")
                    for key, label in (("config_json", "config.json"), ("index_json", "model.safetensors.index.json"),
                                       ("headers_json", "Single header or shard map (optional)")):
                        fields[key] = gr.Textbox(label=label, lines=3)
                        fields[key + "_upload"] = gr.File(label=label, file_types=[".json"], type="binary")
                fields["source"].change(show_source, fields["source"], [preset_group, hub_group, headers_group])
                fields["budget"] = gr.Radio(list(planner.BUDGETS), value="target_bpw", label="Budget")
                fields["amount"] = gr.Number(label="target_bpw", value=3)
                with gr.Group(visible=False) as multiple:
                    fields["targets"] = gr.Textbox(label="Comma-separated targets", value="5, 6")
                    fields["targets_mode"] = gr.Radio(["gib", "bpw"], value="gib", label="Target unit")
                with gr.Group(visible=False) as device:
                    fields["max_model_len"] = gr.Number(label="Context length", value=planner.DEFAULT_MAX_MODEL_LEN)
                    fields["tensor_parallel_size"] = gr.Number(label="Tensor parallel size", value=1)
                    fields["kv_cache_dtype"] = gr.Radio(list(planner.VALID_KV_CACHE_DTYPES), label="KV", value="fp8")
                    fields["gpu_memory_utilization"] = gr.Number(label="Memory utilization",
                                                                 value=planner.DEFAULT_GPU_MEMORY_UTILIZATION)
                    fields["reserve_gib"] = gr.Number(label="Runtime reserve (GiB, blank for automatic)")
                with gr.Group() as manual:
                    with gr.Row():
                        fields["kv_gib"] = gr.Number(label="KV reserve (GiB)", value=0)
                        fields["fixed_overhead_gib"] = gr.Number(label="Fixed overhead (GiB)", value=0)
                fields["budget"].change(show_budget, fields["budget"], [fields["amount"], multiple, device, manual])
                fields["plan_profile"] = gr.Radio(list(planner.PROFILES), value="default", label="Plan profile",
                                                  info="Quality, balanced and speed are experimental.")
                with gr.Accordion("Allocation settings", open=False):
                    fields["scope"] = gr.Radio(list(planner.SCOPES), value="auto", label="Scope")
                    fields["granularity"] = gr.Radio(list(planner.GRANULARITIES), value="auto", label="Granularity")
                    with gr.Row():
                        fields["min_bpw"] = gr.Number(label="Minimum bpw", value=2)
                        fields["max_bpw"] = gr.Number(label="Maximum bpw", value=6)
                    with gr.Row():
                        fields["embed_bpw"] = gr.Number(label="Embedding bpw (optional)")
                        fields["lm_head_bpw"] = gr.Number(label="Output head bpw (optional)")
                submit = gr.Button("Create plan", variant="primary")
            with gr.Column():
                exports = gr.State({})
                comparison = gr.Markdown()
                selector = gr.Dropdown(label="Target to export", choices=[], interactive=True, visible=False)
                with gr.Tab("Summary"):
                    summary = gr.Markdown()
                with gr.Tab("Convert"):
                    gr.Markdown("Save the TOML under the filename after `--plan`. "
                                "For local sources, keep the checkpoint directory name shown in the command.")
                    command = gr.Textbox(label="Run locally", interactive=False)
                    toml = gr.Code(label="Plan TOML", interactive=False)
                with gr.Tab("JSON"):
                    document = gr.Code(label="Plan JSON", language="json", interactive=False)
        outputs = [summary, command, toml, document]
        submit.click(calculate, list(fields.values()), [exports, comparison, selector, *outputs], concurrency_limit=2)
        selector.input(_select, [exports, selector], outputs)
    app.queue(default_concurrency_limit=2, max_size=16)
    return app


def launch():
    build_app().launch(max_file_size="8mb")


if __name__ == "__main__":
    launch()

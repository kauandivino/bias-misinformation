"""Interface de linha de comando: um subcomando por estágio do pipeline.

    python -m provbias acquire            # baixa e verifica as fontes (lock de hashes)
    python -m provbias build              # integra no esquema canônico
    python -m provbias audit              # Estudo 0: auditoria + corpus auditado
    python -m provbias splits             # protocolos de avaliação
    python -m provbias e1 | e2            # estudos confirmatórios (exigem pré-registro congelado)
    python -m provbias embed              # embeddings congelados de um encoder (adendo A1)
    python -m provbias a1-e1 | a1-e2 | a1-compare   # análises do adendo A1 (exigem A1 congelado)

Cada estágio grava um manifesto ``results/<estudo>/_run_<estágio>.json``.
"""

from __future__ import annotations

import argparse
import sys

from provbias.config import load_params, load_sources, subset
from provbias.paths import Paths
from provbias.utils.logging import get_logger, setup_logging
from provbias.utils.manifest import RunManifest

log = get_logger("provbias")


def _cmd_acquire(args, paths: Paths) -> None:
    from provbias.data.acquire import acquire

    sources = load_sources(paths)
    manifest = paths.results_for("e0", "acquire") / "_run.json"
    with RunManifest(paths.root, "acquire", manifest, params={"sources": sorted(sources)}) as run:
        report = acquire(paths, sources, only=args.only, refresh_lock=args.refresh_lock)
        run.add_outputs([paths.sources_lock])
        run.note("files", report)


def _cmd_build(args, paths: Paths) -> None:
    from provbias.data.build import run_build

    params, sources = load_params(paths), load_sources(paths)
    manifest = paths.results_for("e0", "build") / "_run.json"
    used = subset(params, "build.fakebr_text_version", "build.llm4br_text_field", "build.pt_pt_publishers")
    with RunManifest(paths.root, "build", manifest, params=used, inputs=[paths.sources_lock]) as run:
        outputs, notes = run_build(paths, params, sources)
        run.add_outputs(outputs)
        for k, v in notes.items():
            run.note(k, v)


def _cmd_audit(args, paths: Paths) -> None:
    from provbias.audit.run import run_audit

    params, sources = load_params(paths), load_sources(paths)
    manifest = paths.results_for("e0", "audit") / "_run.json"
    used = {"seed": params["seed"], "audit": params["audit"]}
    with RunManifest(paths.root, "audit", manifest, params=used, inputs=[paths.corpus_raw]) as run:
        outputs, notes = run_audit(paths, params, sources)
        run.add_outputs(outputs)
        for k, v in notes.items():
            run.note(k, v)


def _cmd_reconcile(args, paths: Paths) -> None:
    from provbias.audit.release import reconcile_release

    params, sources = load_params(paths), load_sources(paths)
    manifest = paths.results_for("e0", "release") / "_run.json"
    release_file = paths.raw / sources["fakenewsbr_release"]["files"][0]["dest"]
    with RunManifest(paths.root, "reconcile", manifest, params={"seed": params["seed"]},
                     inputs=[release_file, paths.corpus]) as run:
        outputs, notes = reconcile_release(paths, sources, params)
        run.add_outputs(outputs)
        for k, v in notes.items():
            run.note(k, v)


def _cmd_splits(args, paths: Paths) -> None:
    from provbias.splits.build import run_splits

    params = load_params(paths)
    manifest = paths.results_for("e0", "splits") / "_run.json"
    used = {"seed": params["seed"], "splits": params["splits"]}
    with RunManifest(paths.root, "splits", manifest, params=used, inputs=[paths.corpus]) as run:
        outputs, notes = run_splits(paths, params)
        run.add_outputs(outputs)
        for k, v in notes.items():
            run.note(k, v)


def _cmd_embed(args, paths: Paths) -> None:
    from provbias.encoders.embed import results_root, run_embed

    params = load_params(paths)
    manifest = results_root(paths, args.rep) / "embed" / "_run.json"
    used = {"seed": params["seed"], "e1.window_tokens": params["e1"]["window_tokens"],
            "encoders": {args.rep: params["encoders"][args.rep]}}
    with RunManifest(paths.root, f"embed:{args.rep}", manifest, params=used,
                     inputs=[paths.corpus, paths.splits]) as run:
        outputs, notes = run_embed(paths, params, args.rep, levels=args.levels)
        run.add_outputs(outputs)
        for k, v in notes.items():
            run.note(k, v)


def _cmd_embed_verify(args, paths: Paths) -> None:
    from provbias.encoders.embed import results_root
    from provbias.encoders.verify import run_verify

    params = load_params(paths)
    manifest = results_root(paths, args.rep) / "embed_verify" / "_run.json"
    used = {"seed": params["seed"], "e1.window_tokens": params["e1"]["window_tokens"],
            "encoders": {args.rep: params["encoders"][args.rep]}}
    with RunManifest(paths.root, f"embed-verify:{args.rep}", manifest, params=used,
                     inputs=[paths.corpus, paths.splits]) as run:
        outputs, notes = run_verify(paths, params, args.rep)
        run.add_outputs(outputs)
        for k, v in notes.items():
            run.note(k, v)


def _cmd_a1(args, paths: Paths) -> None:
    """Adendo A1: E1/E2 com embeddings congelados e a comparação pareada com o TF-IDF."""
    from provbias.encoders.common import FamilyPaths, embedding_files, require_frozen_addendum
    from provbias.experiments.common import e2_out_dir, results_dir
    from provbias.experiments.hypotheses import evaluate_e1, evaluate_e2

    params = load_params(paths)
    rep = params["a1"]["representation"]
    fp = FamilyPaths(paths.root, rep=rep)
    exploratory = getattr(args, "exploratory", False)
    scenario = getattr(args, "scenario", "main")
    mode = require_frozen_addendum(paths, "A1", study=args.cmd, rep=rep, allow_exploratory=exploratory)
    if args.cmd == "a1-e1":
        out_dir = results_dir(fp, "e1", exploratory)
    elif args.cmd == "a1-e2":
        out_dir = e2_out_dir(fp, exploratory, scenario)
    else:
        out_dir = fp.results_for("compare")
    inputs = [paths.corpus, paths.splits, paths.root / "projeto" / "preregistro_A1.yaml",
              *embedding_files(paths, rep)]
    used = {"seed": params["seed"], "a1": params["a1"], "hypotheses": params["hypotheses"]}
    with RunManifest(paths.root, f"{args.cmd}:{mode}:{scenario}", out_dir / "_run.json", params=used,
                     inputs=inputs) as rm:
        if args.cmd == "a1-e1":
            from provbias.encoders.e1 import run_e1_family

            outputs, notes = run_e1_family(paths, params, exploratory=exploratory)
            h_out, h_notes = evaluate_e1(fp, params, exploratory=exploratory)
        elif args.cmd == "a1-e2":
            from provbias.encoders.e2 import run_e2_family

            outputs, notes = run_e2_family(paths, params, exploratory=exploratory, scenario=scenario)
            h_out, h_notes = evaluate_e2(fp, params, exploratory=exploratory, scenario=scenario)
        else:
            from provbias.encoders.compare import run_compare

            outputs, notes = run_compare(paths, params)
            h_out, h_notes = [], {}
        rm.add_outputs(outputs + h_out)
        for k, v in {**notes, **h_notes}.items():
            rm.note(k, v)
        if h_notes:
            log.info("Decisões (%s): %s", rep, h_notes.get("decisions"))


def _cmd_a1_consistency(args, paths: Paths) -> None:
    """Verificações de consistência do A1 (pareamento, baselines idênticos, mesmas reamostras)."""
    from provbias.checks.a1_consistency import run_consistency
    from provbias.encoders.common import FamilyPaths

    params = load_params(paths)
    fp = FamilyPaths(paths.root, rep=params["a1"]["representation"])
    with RunManifest(paths.root, "a1-consistency", fp.results_for("consistency") / "_run.json",
                     params={"a1": params["a1"]}, inputs=[paths.corpus, paths.splits]) as rm:
        outputs, notes = run_consistency(paths, params)
        rm.add_outputs(outputs)
        for k, v in notes.items():
            rm.note(k, v)


A2_PARTS = {"a2-probe": "probe", "a2-tension": "tension", "a2-erasure": "erasure", "a2-cgrid": "cgrid",
            "a2-report": "report"}


def _cmd_a2(args, paths: Paths) -> None:
    """Adendo A2 (Estudo 4 com o encoder congelado + brechas do A1)."""
    from provbias.e4.common import a2_results, addendum_file, artifacts, require_frozen_a2

    params = load_params(paths)
    rep = params["a2"]["representation"]
    exploratory = getattr(args, "exploratory", False)
    mode = require_frozen_a2(paths, rep, study=args.cmd, allow_exploratory=exploratory)
    part = A2_PARTS[args.cmd]
    inputs = [paths.corpus, paths.splits, addendum_file(paths), *artifacts(paths, rep).values()]
    used = {"seed": params["seed"], "a1": params["a1"], "a2": params["a2"], "hypotheses": params["hypotheses"],
            "e1.class_map": params["e1"]["class_map"]}
    with RunManifest(paths.root, f"{args.cmd}:{mode}", a2_results(paths, rep, part, exploratory) / "_run.json",
                     params=used, inputs=inputs) as rm:
        if part == "probe":
            from provbias.e4.probes import run_probes as fn
        elif part == "tension":
            from provbias.e4.tension import run_tension as fn
        elif part == "erasure":
            from provbias.e4.erasure import run_erasure as fn
        elif part == "cgrid":
            from provbias.e4.cgrid import run_cgrid as fn
        else:
            from provbias.e4.report import run_report as fn
        outputs, notes = fn(paths, params, exploratory=exploratory)
        rm.add_outputs(outputs)
        for k, v in notes.items():
            rm.note(k, v)
        log.info("A2 %s (%s): %s", part, mode, notes.get("decisions", ""))


def _check_a3_bundle(paths: Paths, src) -> None:
    """O código que rodou na GPU (commit em ``bundle.json``) não pode diferir do congelado em código,
    parâmetros, texto do adendo ou notebook (V1 do pré-registro A3)."""
    import json
    import subprocess

    import yaml

    from provbias.a3.common import addendum_file

    b = src / "bundle.json"
    if not b.exists():
        raise RuntimeError(f"{b} ausente: não há como conferir o código que rodou na GPU")
    commit = json.loads(b.read_text(encoding="utf-8"))["commit"]
    frozen = yaml.safe_load(addendum_file(paths).read_text(encoding="utf-8"))["frozen_commit"]
    r = subprocess.run(["git", "diff", "--quiet", frozen, commit, "--", "src", "params.yaml", "projeto/preregistro_A3.md",
                        "kaggle"], cwd=paths.root)
    if r.returncode != 0:
        raise RuntimeError(f"o código da GPU ({commit[:12]}) difere do congelado ({frozen[:12]}) ou o commit não existe aqui")
    log.info("A3: código da GPU (%s) equivalente ao congelado (%s)", commit[:12], frozen[:12])


def _cmd_a3(args, paths: Paths) -> None:
    """Adendo A3 (ajuste fino): a3-finetune (GPU) | a3-integrate | a3-analysis (CPU)."""
    from pathlib import Path

    from provbias.a3.common import addendum_file, local_artifacts, require_frozen_a3, results_root

    params = load_params(paths)
    exploratory = getattr(args, "exploratory", False)
    mode = require_frozen_a3(paths, args.cmd, allow_exploratory=exploratory)
    used = {"seed": params["seed"], "a3": params["a3"], "a2": params["a2"], "hypotheses": params["hypotheses"],
            "encoders": {params["a3"]["base"]: params["encoders"][params["a3"]["base"]]}}
    if args.cmd == "a3-finetune":
        out = Path(args.out)
        with RunManifest(paths.root, f"{args.cmd}:{mode}", out / "_run_finetune.json", params=used,
                         inputs=[paths.corpus, paths.splits, addendum_file(paths)]) as rm:
            from provbias.a3.finetune import run_finetune

            _, notes = run_finetune(paths, params, out, max_hours=args.max_hours, only=args.only, exploratory=exploratory)
            for k, v in notes.items():
                rm.note(k, v)
        log.info("A3: concluídas %d, puladas %d, faltam %d", len(notes["done"]), len(notes["skipped"]), len(notes["remaining"]))
        return
    src = Path(args.src)
    if mode == "confirmatory":
        _check_a3_bundle(paths, src)
    part = "finetune" if args.cmd == "a3-integrate" else "report"
    with RunManifest(paths.root, f"{args.cmd}:{mode}", results_root(paths, params) / part / f"_run_{args.cmd}.json",
                     params=used, inputs=[paths.corpus, paths.splits, addendum_file(paths), *local_artifacts(paths).values(),
                                          *sorted(src.glob("jobs/*/job.json"))]) as rm:
        if args.cmd == "a3-integrate":
            from provbias.a3.integrate import run_integrate as fn
        else:
            from provbias.a3.analysis import run_analysis as fn
        outputs, notes = (fn(paths, params, src, exploratory=exploratory) if args.cmd == "a3-integrate"
                          else fn(paths, params, src))
        rm.add_outputs(outputs)
        for k, v in notes.items():
            rm.note(k, v)
        log.info("A3 %s (%s): %s", args.cmd, mode, notes.get("decisions", ""))


def _cmd_a5(args, paths: Paths) -> None:
    """Adendo A5 (mitigação durante o treino): a5-finetune (GPU) | a5-analysis (CPU)."""
    from pathlib import Path

    import pandas as pd

    from provbias.a5.common import (
        a3_src,
        addendum_file,
        artifacts,
        check_bundle,
        folds_for,
        require_frozen_a5,
        results_root,
    )

    params = load_params(paths)
    exploratory = getattr(args, "exploratory", False)
    mode = require_frozen_a5(paths, params, args.cmd, allow_exploratory=exploratory)
    used = {"seed": params["seed"], "a5": params["a5"], "a3": params["a3"], "a4": params["a4"],
            "a2_probe": params["a2"]["probe"], "encoders": {params["a5"]["base"]: params["encoders"][params["a5"]["base"]]}}
    if args.cmd == "a5-finetune":
        out = Path(args.out)
        with RunManifest(paths.root, f"{args.cmd}:{mode}", out / f"_run_finetune_{args.worker}.json", params=used,
                         inputs=[paths.corpus, paths.splits, addendum_file(paths)]) as rm:
            from provbias.a5.train import run_finetune

            _, notes = run_finetune(paths, params, out, max_hours=args.max_hours, only=args.only, exploratory=exploratory,
                                    worker=args.worker)
            for k, v in notes.items():
                rm.note(k, v)
        log.info("A5 %s: concluídas %d, puladas %d, com outro processo %d, faltam %d", args.worker, len(notes["done"]),
                 len(notes["skipped"]), len(notes["taken_by_other"]), len(notes["remaining"]))
        return
    src = Path(args.src)
    if mode == "confirmatory":
        check_bundle(paths, src)
    out = results_root(paths)
    if mode == "exploratory":
        out = out / "exploratory"
        params = {**params, "_a5_out": str(out)}
    folds = folds_for(params, pd.read_parquet(paths.splits))
    with RunManifest(paths.root, f"{args.cmd}:{mode}", out / "_run.json", params=used,
                     inputs=[paths.corpus, paths.splits, addendum_file(paths), *artifacts(paths, params, folds).values(),
                             *sorted(src.glob("jobs/*/job.json"))]) as rm:
        from provbias.a5.analysis import run_analysis

        outputs, notes = run_analysis(paths, params, src, a3_src(paths, params))
        rm.add_outputs(outputs)
        for k, v in notes.items():
            rm.note(k, v)
    log.info("A5 %s (%s): %s", args.cmd, mode, notes.get("decisions", ""))


def _cmd_a4(args, paths: Paths) -> None:
    """Adendo A4 (calibração e limiar fora da fonte; CPU)."""
    from provbias.a4.common import addendum_file, artifacts, require_frozen_a4, results_root
    from provbias.a4.report import run_calibration

    params = load_params(paths)
    mode = require_frozen_a4(paths, params, args.cmd, allow_exploratory=args.exploratory)
    used = {"seed": params["seed"], "a4": params["a4"]}
    out = results_root(paths)
    if mode == "exploratory":
        out = out / "exploratory"
        params = {**params, "_a4_out": str(out)}
    with RunManifest(paths.root, f"{args.cmd}:{mode}", out / "_run.json", params=used,
                     inputs=[paths.corpus, addendum_file(paths), *artifacts(paths, params).values()]) as rm:
        outputs, notes = run_calibration(paths, params)
        rm.add_outputs(outputs)
        for k, v in notes.items():
            rm.note(k, v)
    log.info("A4 %s (%s): %s", args.cmd, mode, notes.get("decisions", ""))


def _cmd_a6(args, paths: Paths) -> None:
    """Adendo A6 (mitigação no treino + k rótulos no limiar; CPU)."""
    from provbias.a6.common import addendum_file, artifacts, require_frozen_a6, results_root
    from provbias.a6.report import run_combine

    params = load_params(paths)
    mode = require_frozen_a6(paths, params, args.cmd, allow_exploratory=args.exploratory)
    used = {"seed": params["seed"], "a6": params["a6"], "a4": params["a4"]}
    out = results_root(paths)
    if mode == "exploratory":
        out = out / "exploratory"
        params = {**params, "_a6_out": str(out)}
    with RunManifest(paths.root, f"{args.cmd}:{mode}", out / "_run.json", params=used,
                     inputs=[paths.corpus, addendum_file(paths), *artifacts(paths, params).values()]) as rm:
        outputs, notes = run_combine(paths, params)
        rm.add_outputs(outputs)
        for k, v in notes.items():
            rm.note(k, v)
    log.info("A6 %s (%s): %s", args.cmd, mode, notes.get("decisions", ""))


def _cmd_a7(args, paths: Paths) -> None:
    """Adendo A7 (detector mitigado e rótulos locais juntos; CPU)."""
    from provbias.a7.common import addendum_file, artifacts, require_frozen_a7, results_root
    from provbias.a7.report import run_joint

    params = load_params(paths)
    mode = require_frozen_a7(paths, params, args.cmd, allow_exploratory=args.exploratory)
    used = {"seed": params["seed"], "a7": params["a7"], "a6": params["a6"], "a4": params["a4"]}
    out = results_root(paths)
    if mode == "exploratory":
        out = out / "exploratory"
        params = {**params, "_a7_out": str(out)}
    with RunManifest(paths.root, f"{args.cmd}:{mode}", out / "_run.json", params=used,
                     inputs=[paths.corpus, addendum_file(paths), *artifacts(paths, params).values()]) as rm:
        outputs, notes = run_joint(paths, params)
        rm.add_outputs(outputs)
        for k, v in notes.items():
            rm.note(k, v)
    log.info("A7 %s (%s): %s", args.cmd, mode, notes.get("decisions", ""))


def _cmd_a8(args, paths: Paths) -> None:
    """Adendo A8 (soma de escores em detectores novos): a8-linear (CPU) | a8-gpu (GPU) | a8-analysis (CPU)."""
    from pathlib import Path

    from provbias.a8.common import addendum_file, artifacts, check_bundle, require_frozen_a8, results_root

    params = load_params(paths)
    mode = require_frozen_a8(paths, params, args.cmd, allow_exploratory=args.exploratory)
    used = {"seed": params["seed"], **{k: params[k] for k in ("a8", "a6", "a5", "a4")}, "a3_finetune": params["a3"]["finetune"]}
    base = [paths.corpus, paths.splits, addendum_file(paths)]
    if args.cmd == "a8-gpu":
        from provbias.a8.gpu import run_gpu

        out = Path(args.out)
        with RunManifest(paths.root, f"{args.cmd}:{mode}", out / f"_run_{args.worker}.json", params=used, inputs=base) as rm:
            notes = run_gpu(paths, params, out, tier=args.tier, max_hours=args.max_hours, only=args.only, exploratory=args.exploratory,
                            worker=args.worker, limit=args.limit)
            for k, v in notes.items():
                rm.note(k, v)
        log.info("A8 %s: concluídas %d, puladas %d, com outro processo %d, falharam %d, faltam %d", args.worker, len(notes["done"]),
                 len(notes["skipped"]), len(notes["taken_by_other"]), len(notes["failed"]), len(notes["remaining"]))
        if notes["failed"]:
            sys.exit(2)
        return
    from provbias.a8.run import run_analysis, run_linear

    part = "l" if args.cmd == "a8-linear" else "g"
    out, src = results_root(paths, part), []
    if mode == "exploratory":
        params = {**params, "_a8_out": str(out.parent / "exploratory")}
        out = out.parent / "exploratory" / part
    if part == "g":
        src = sorted(Path(args.src).glob("jobs/*/job.json"))
        if mode == "confirmatory":
            check_bundle(paths, Path(args.src))
    with RunManifest(paths.root, f"{args.cmd}:{mode}", out / "_run.json", params=used,
                     inputs=[*base, *artifacts(paths, params).values(), *src]) as rm:
        outputs, notes = run_linear(paths, params) if part == "l" else run_analysis(paths, params, Path(args.src))
        rm.add_outputs(outputs)
        for k, v in notes.items():
            rm.note(k, v)
    log.info("A8 %s (%s): %s", args.cmd, mode, notes.get("conclusion", ""))


def _cmd_a9(args, paths: Paths) -> None:
    """Adendo A9 (soma de escores em fontes nunca usadas): a9-data | a9-embed | a9-linear (CPU) | a9-gpu (GPU) | a9-analysis (CPU)."""
    from pathlib import Path

    from provbias.a9.common import (
        a9_paths,
        addendum_file,
        artifacts,
        check_bundle,
        processed_root,
        require_frozen_a9,
        results_root,
    )

    params, p9 = load_params(paths), a9_paths(paths)
    used = {"seed": params["seed"], "a9": params["a9"], "a6_control": params["a6"]["control"], "a8_encoders": params["a8"]["encoders"],
            "a5_methods": params["a5"]["methods"], "a3_finetune": params["a3"]["finetune"]}
    if args.cmd == "a9-data":                                   # sem portão: só textos, rótulos e divisão; nenhum modelo
        from provbias.a9.data import run_data

        with RunManifest(paths.root, args.cmd, results_root(paths, "data") / "_run.json",
                         params={k: params[k] for k in ("seed", "audit", "splits")}, inputs=[paths.corpus, p9.sources_yaml]) as rm:
            outputs, notes = run_data(paths, params)
            rm.add_outputs(outputs)
            for k, v in notes.items():
                rm.note(k, v)
        return
    mode = require_frozen_a9(paths, params, args.cmd, allow_exploratory=args.exploratory)
    base = [p9.corpus, p9.splits, addendum_file(paths)]
    if args.cmd == "a9-gpu":
        from provbias.a9.gpu import run_gpu

        out = Path(args.out)
        with RunManifest(paths.root, f"{args.cmd}:{mode}", out / f"_run_{args.worker}.json", params=used, inputs=base) as rm:
            notes = run_gpu(paths, params, out, max_hours=args.max_hours, only=args.only, exploratory=args.exploratory, worker=args.worker,
                            limit=args.limit)
            for k, v in notes.items():
                rm.note(k, v)
        log.info("A9 %s: concluídas %d, puladas %d, com outro processo %d, falharam %d, faltam %d", args.worker, len(notes["done"]),
                 len(notes["skipped"]), len(notes["taken_by_other"]), len(notes["failed"]), len(notes["remaining"]))
        if notes["failed"]:
            sys.exit(2)
        return
    from provbias.a9.linear import run_embed
    from provbias.a9.run import run_analysis, run_linear

    part = {"a9-embed": "embed", "a9-linear": "l", "a9-analysis": "g"}[args.cmd]
    out, src = results_root(paths, part), []
    if mode == "exploratory":
        params = {**params, "_a9_out": str(out.parent / "exploratory")}
        out = out.parent / "exploratory" / part
    if part == "g":
        src = sorted(Path(args.src).glob("jobs/*/job.json"))
        if mode == "confirmatory":
            check_bundle(paths, Path(args.src))
    if part != "embed":
        src += [processed_root(paths) / "embeddings" / n for n in ("L0.npy", "L0_index.parquet")]
    with RunManifest(paths.root, f"{args.cmd}:{mode}", out / "_run.json", params=used, inputs=[*base, *artifacts(paths, params).values(), *src]) as rm:
        outputs, notes = {"embed": lambda: run_embed(paths, params), "l": lambda: run_linear(paths, params),
                          "g": lambda: run_analysis(paths, params, Path(args.src))}[part]()
        rm.add_outputs(outputs)
        for k, v in notes.items():
            rm.note(k, v)
    log.info("A9 %s (%s): %s", args.cmd, mode, notes.get("conclusion", ""))


def _cmd_study(args, paths: Paths) -> None:
    from provbias.experiments.common import e2_out_dir, results_dir
    from provbias.experiments.gate import require_frozen_preregistration
    from provbias.experiments.hypotheses import evaluate_e1, evaluate_e2

    mode = require_frozen_preregistration(paths, study=args.cmd, allow_exploratory=args.exploratory)
    params = load_params(paths)
    scenario = getattr(args, "scenario", "main")
    out_dir = (results_dir(paths, "e1", args.exploratory) if args.cmd == "e1"
               else e2_out_dir(paths, args.exploratory, scenario))
    manifest = out_dir / "_run.json"
    with RunManifest(paths.root, f"{args.cmd}:{mode}:{scenario}", manifest, params=params,
                     inputs=[paths.corpus, paths.splits, paths.root / "projeto" / "preregistro.yaml"]) as rm:
        if args.cmd == "e1":
            from provbias.experiments.e1_identifiability import run_e1

            outputs, notes = run_e1(paths, params, exploratory=args.exploratory)
            h_out, h_notes = evaluate_e1(paths, params, exploratory=args.exploratory)
        else:
            from provbias.experiments.e2_dependence import run_e2

            outputs, notes = run_e2(paths, params, exploratory=args.exploratory, scenario=scenario)
            h_out, h_notes = evaluate_e2(paths, params, exploratory=args.exploratory, scenario=scenario)
        rm.add_outputs(outputs + h_out)
        for k, v in {**notes, **h_notes}.items():
            rm.note(k, v)
        log.info("Decisões: %s", h_notes.get("decisions"))


def _cmd_e3(args, paths: Paths) -> None:
    """Adendo A10 (Estudo 3): e3-texts (sem modelo) | e3-tfidf | e3-bert | e3-analysis, todos em CPU."""
    from provbias.e3.common import (
        addendum_file,
        artifacts,
        coverage_path,
        processed_root,
        require_frozen_e3,
        results_root,
        texts_path,
    )

    params = load_params(paths)
    used = {"seed": params["seed"], "e3": params["e3"]}
    if args.cmd == "e3-texts":                                   # sem portão: só textos; nenhum modelo
        from provbias.a9.common import a9_paths
        from provbias.e3.fit import run_texts
        from provbias.e3.texts import build

        with RunManifest(paths.root, args.cmd, results_root(paths, "texts") / "_run.json", params=used, inputs=[paths.corpus, a9_paths(paths).corpus]) as rm:
            outputs, notes = run_texts(paths, params, build)
            rm.add_outputs(outputs)
            for k, v in notes.items():
                rm.note(k, v)
        return
    mode, part = require_frozen_e3(paths, params, args.cmd), args.cmd.removeprefix("e3-")
    root = processed_root(paths)
    preds = [root / d / f"{p}.parquet" for d in {"tfidf": [], "bert": ["tfidf"], "analysis": ["tfidf", "bert"]}[part] for p in ("RG", "LODO")]
    manifest = results_root(paths, "l" if part == "analysis" else part) / "_run.json"
    with RunManifest(paths.root, args.cmd, manifest, params=used, inputs=[addendum_file(paths), texts_path(paths), coverage_path(paths), *artifacts(paths, params).values(), *preds]) as rm:
        rm.note("mode", mode)
        if part == "tfidf":
            from provbias.e3.fit import run_tfidf

            outputs, notes = run_tfidf(paths, params)
        elif part == "bert":
            import pandas as pd

            from provbias.e3.analysis import id_drop
            from provbias.e3.fit import run_bert
            from provbias.experiments.common import load_inputs

            items = load_inputs(paths)[0][["rid", "source", "label"]].reset_index(drop=True)
            tf = pd.read_parquet(root / "tfidf" / "RG.parquet")
            outputs, notes = run_bert(paths, params, lambda P: id_drop({"tfidf": tf, "bert": P}, items, params["e3"]["sources"]))
        else:
            from provbias.e3.analysis import run_analysis

            outputs, notes = run_analysis(paths, params)
        rm.add_outputs(outputs)
        for k, v in notes.items():
            rm.note(k, v)


def _cmd_e3g(args, paths: Paths) -> None:
    """Adendo A10, parte G: e3g-gpu (GPU) | e3g-jobs (lista de tarefas de uma fase) | e3g-analysis (CPU)."""
    import json
    from pathlib import Path

    from provbias.e3g.common import (
        addendum_file,
        artifacts,
        check_bundle,
        data_files,
        phase_jobs,
        require_frozen_e3g,
        results_root,
    )

    params = load_params(paths)
    if args.cmd == "e3g-jobs":
        print(json.dumps([j.id for j in phase_jobs(paths, params, Path(args.out), args.phase)]))
        return
    mode = require_frozen_e3g(paths, params, args.cmd, allow_exploratory=args.exploratory)
    used = {"seed": params["seed"], "e3": params["e3"], "e3g": params["e3g"], "a3_finetune": params["a3"]["finetune"], "a8_encoders": params["a8"]["encoders"]}
    if args.cmd == "e3g-gpu":
        from provbias.e3g.gpu import run_gpu

        out = Path(args.out)
        inputs = [addendum_file(paths), *[f for f, _ in data_files(paths).values()]]
        with RunManifest(paths.root, f"{args.cmd}:{mode}", out / f"_run_{args.phase}_{args.worker}.json", params=used, inputs=inputs) as rm:
            notes = run_gpu(paths, params, out, args.phase, max_hours=args.max_hours, only=args.only, exploratory=args.exploratory, worker=args.worker,
                            limit=args.limit, weights=args.weights)
            for k, v in notes.items():
                rm.note(k, v)
        log.info("E3G %s (%s): concluídas %d, puladas %d, com outro processo %d, falharam %d, faltam %d", args.worker, args.phase, len(notes["done"]),
                 len(notes["skipped"]), len(notes["taken_by_other"]), len(notes["failed"]), len(notes["remaining"]))
        if notes["failed"]:
            sys.exit(2)
        return
    from provbias.e3g.analysis import run_analysis

    src, out = Path(args.src), results_root(paths)
    if mode == "exploratory":
        out = out.parent / "g_exploratory"
    else:
        check_bundle(paths, src)
    with RunManifest(paths.root, f"{args.cmd}:{mode}", out / "_run.json", params=used,
                     inputs=[addendum_file(paths), *artifacts(paths, params).values(), *sorted(src.glob("jobs/*/job.json"))]) as rm:
        outputs, notes = run_analysis(paths, params, src, out)
        rm.add_outputs(outputs)
        for k, v in notes.items():
            rm.note(k, v)
    log.info("E3G (%s): %s", mode, notes["decisoes"])


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="provbias", description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--log-level", default="INFO")
    sub = p.add_subparsers(dest="cmd", required=True)

    a = sub.add_parser("acquire", help="baixa e verifica as fontes")
    a.add_argument("--only", nargs="*", help="ids de fontes (padrão: todas)")
    a.add_argument("--refresh-lock", nargs="*", default=[],
                   help="fontes cujo hash no lock pode ser atualizado (mudança consciente)")
    a.set_defaults(func=_cmd_acquire)

    sub.add_parser("build", help="integra as fontes no esquema canônico").set_defaults(func=_cmd_build)
    sub.add_parser("audit", help="Estudo 0: auditoria").set_defaults(func=_cmd_audit)
    sub.add_parser("reconcile", help="audita o FakenewsBR publicado contra o corpus auditado"
                   ).set_defaults(func=_cmd_reconcile)
    sub.add_parser("splits", help="gera os protocolos de avaliação").set_defaults(func=_cmd_splits)

    for study in ("e1", "e2"):
        s = sub.add_parser(study, help=f"Estudo {study.upper()} (exige pré-registro congelado)")
        s.add_argument("--exploratory", action="store_true",
                       help="roda em modo EXPLORATÓRIO (resultados marcados; não confirmatórios)")
        if study == "e2":
            s.add_argument("--scenario", default="main", choices=["main", "S1", "S2", "S3", "S4", "S5"],
                           help="análise principal ou de sensibilidade pré-registrada")
        s.set_defaults(func=_cmd_study)

    e = sub.add_parser("embed", help="extrai embeddings congelados de um encoder (adendo A1; sem rótulos)")
    e.add_argument("--rep", default="bertimbau_base", help="chave em params.yaml -> encoders")
    e.add_argument("--levels", nargs="*", help="níveis da escada (padrão: os de params)")
    e.set_defaults(func=_cmd_embed)
    ev = sub.add_parser("embed-verify", help="confere integridade e alinhamento rid→linha dos embeddings (sem rótulos)")
    ev.add_argument("--rep", default="bertimbau_base", help="chave em params.yaml -> encoders")
    ev.set_defaults(func=_cmd_embed_verify)

    for cmd, desc in (("a1-e1", "E1 com embeddings congelados"), ("a1-e2", "E2 com embeddings congelados"),
                      ("a1-compare", "comparação pareada TF-IDF × embeddings (descritiva)")):
        s = sub.add_parser(cmd, help=f"Adendo A1: {desc} (exige preregistro_A1.yaml congelado)")
        if cmd != "a1-compare":
            s.add_argument("--exploratory", action="store_true", help="modo EXPLORATÓRIO (não confirmatório)")
        if cmd == "a1-e2":
            s.add_argument("--scenario", default="main", choices=["main", "S1", "S2", "S3", "S4"],
                           help="análise principal ou sensibilidade pré-registrada no A1")
        s.set_defaults(func=_cmd_a1)

    sub.add_parser("a1-consistency", help="Adendo A1: verificações de consistência com o TF-IDF (sem hipóteses)"
                   ).set_defaults(func=_cmd_a1_consistency)

    for cmd, desc in (("a2-probe", "E4.1 sondagem por camada"), ("a2-tension", "tensão E1×E2 e brechas G2/G3"),
                      ("a2-erasure", "E4.3 apagamento linear da fonte (LEACE)"),
                      ("a2-cgrid", "brecha G1: grade de C estendida"), ("a2-report", "decisões do adendo A2")):
        s = sub.add_parser(cmd, help=f"Adendo A2: {desc} (exige preregistro_A2.yaml congelado)")
        s.add_argument("--exploratory", action="store_true", help="modo EXPLORATÓRIO (não confirmatório)")
        s.set_defaults(func=_cmd_a2)

    s = sub.add_parser("a3-finetune", help="Adendo A3: ajuste fino na GPU (Kaggle/Colab); retomável")
    s.add_argument("--out", required=True, help="diretório das saídas (ex.: /kaggle/working/a3)")
    s.add_argument("--max-hours", type=float, default=11.0, help="não inicia tarefa que estoure este orçamento")
    s.add_argument("--only", nargs="*", help="ids de tarefas (padrão: todas as pré-registradas)")
    s.add_argument("--exploratory", action="store_true", help="modo EXPLORATÓRIO (não confirmatório)")
    s.set_defaults(func=_cmd_a3)
    for cmd, desc in (("a3-integrate", "importa e verifica as saídas da GPU; avaliador congelado (H2·F, H3a·F)"),
                      ("a3-analysis", "sondas, LEACE, comparação pareada e decisões H5·F")):
        s = sub.add_parser(cmd, help=f"Adendo A3: {desc}")
        s.add_argument("--src", required=True, help="diretório baixado da GPU (contém jobs/)")
        if cmd == "a3-integrate":
            s.add_argument("--exploratory", action="store_true", help="modo EXPLORATÓRIO (não confirmatório)")
        s.set_defaults(func=_cmd_a3)

    s = sub.add_parser("a4-calibration", help="Adendo A4: calibração e limiar fora da fonte (exige preregistro_A4.yaml)")
    s.add_argument("--exploratory", action="store_true", help="roda sem o portão (resultados NÃO confirmatórios)")
    s.set_defaults(func=_cmd_a4)

    s = sub.add_parser("a5-finetune", help="Adendo A5: ajuste fino com mitigação na GPU (Kaggle); retomável, 1 processo por GPU")
    s.add_argument("--out", required=True, help="diretório das saídas (ex.: /kaggle/working/a5)")
    s.add_argument("--max-hours", type=float, default=11.0, help="não inicia tarefa que estoure este orçamento")
    s.add_argument("--only", nargs="*", help="ids de tarefas (padrão: todas as pré-registradas)")
    s.add_argument("--worker", default="w0", help="nome deste processo (reservas em <out>/claims)")
    s.add_argument("--exploratory", action="store_true", help="modo EXPLORATÓRIO (não confirmatório)")
    s.set_defaults(func=_cmd_a5)
    s = sub.add_parser("a5-analysis", help="Adendo A5: verificação, decisões H7a–H7c e leituras (CPU)")
    s.add_argument("--src", required=True, help="diretório baixado da GPU (contém jobs/)")
    s.add_argument("--exploratory", action="store_true", help="roda sem o portão (resultados NÃO confirmatórios)")
    s.set_defaults(func=_cmd_a5)

    s = sub.add_parser("a6-combine", help="Adendo A6: mitigação no treino + k rótulos no limiar (exige preregistro_A6.yaml)")
    s.add_argument("--exploratory", action="store_true", help="roda sem o portão (resultados NÃO confirmatórios)")
    s.set_defaults(func=_cmd_a6)

    s = sub.add_parser("a7-joint", help="Adendo A7: detector mitigado e rótulos locais juntos (exige preregistro_A7.yaml)")
    s.add_argument("--exploratory", action="store_true", help="roda sem o portão (resultados NÃO confirmatórios)")
    s.set_defaults(func=_cmd_a7)

    s = sub.add_parser("a8-linear", help="Adendo A8, parte L: soma de escores em detectores lineares (CPU; exige preregistro_A8.yaml)")
    s.add_argument("--exploratory", action="store_true", help="roda sem o portão (resultados NÃO confirmatórios)")
    s.set_defaults(func=_cmd_a8)
    s = sub.add_parser("a8-gpu", help="Adendo A8, parte G: detectores novos na GPU (Kaggle/Colab); retomável, 1 processo por GPU")
    s.add_argument("--out", required=True, help="diretório das saídas")
    s.add_argument("--tier", default="nucleo", choices=["nucleo", "opcional", "tudo"], help="parte da matriz pré-registrada")
    s.add_argument("--max-hours", type=float, default=11.0, help="não inicia tarefa que estoure este orçamento")
    s.add_argument("--only", nargs="*", help="ids de tarefas (padrão: todas do nível)")
    s.add_argument("--worker", default="w0", help="nome deste processo (reservas em <out>/claims)")
    s.add_argument("--limit", type=int, help="itens por parte, para testar o ambiente (só com --exploratory)")
    s.add_argument("--exploratory", action="store_true", help="modo EXPLORATÓRIO (não confirmatório)")
    s.set_defaults(func=_cmd_a8)
    s = sub.add_parser("a8-analysis", help="Adendo A8, parte G: verificação, decisões e leituras (CPU)")
    s.add_argument("--src", required=True, help="diretório baixado da GPU (contém jobs/)")
    s.add_argument("--exploratory", action="store_true", help="roda sem o portão (resultados NÃO confirmatórios)")
    s.set_defaults(func=_cmd_a8)

    s = sub.add_parser("a9-data", help="Adendo A9: baixa e audita as fontes novas e monta a divisão (sem modelo; não exige portão)")
    s.set_defaults(func=_cmd_a9)
    for name, text in (("a9-embed", "BERTimbau congelado nas fontes novas (CPU; retomável)"),
                       ("a9-linear", "parte L: soma de escores em fontes novas, detectores lineares (CPU)")):
        s = sub.add_parser(name, help=f"Adendo A9, {text}; exige preregistro_A9.yaml")
        s.add_argument("--exploratory", action="store_true", help="roda sem o portão (resultados NÃO confirmatórios)")
        s.set_defaults(func=_cmd_a9)
    s = sub.add_parser("a9-gpu", help="Adendo A9, parte G: detectores ajustados na GPU (Kaggle/Colab); retomável, 1 processo por GPU")
    s.add_argument("--out", required=True, help="diretório das saídas")
    s.add_argument("--max-hours", type=float, default=11.0, help="não inicia tarefa que estoure este orçamento")
    s.add_argument("--only", nargs="*", help="ids de tarefas (padrão: todas)")
    s.add_argument("--worker", default="w0", help="nome deste processo (reservas em <out>/claims)")
    s.add_argument("--limit", type=int, help="itens por parte, para testar o ambiente (só com --exploratory)")
    s.add_argument("--exploratory", action="store_true", help="modo EXPLORATÓRIO (não confirmatório)")
    s.set_defaults(func=_cmd_a9)
    s = sub.add_parser("a9-analysis", help="Adendo A9, parte G: verificação, decisões e leituras (CPU)")
    s.add_argument("--src", required=True, help="diretório baixado da GPU (contém jobs/)")
    s.add_argument("--exploratory", action="store_true", help="roda sem o portão (resultados NÃO confirmatórios)")
    s.set_defaults(func=_cmd_a9)

    for name, text in (("e3-texts", "textos com cada artefato neutralizado e placebos (sem modelo; não exige portão)"),
                       ("e3-tfidf", "ajustes do TF-IDF por condição; exige preregistro_A10.yaml"),
                       ("e3-bert", "BERTimbau congelado por condição (retomável); exige preregistro_A10.yaml"),
                       ("e3-analysis", "decisões da H4 e leituras; exige preregistro_A10.yaml")):
        s = sub.add_parser(name, help=f"Adendo A10 (Estudo 3), {text}")
        s.set_defaults(func=_cmd_e3)

    s = sub.add_parser("e3g-gpu", help="Adendo A10, parte G: BERTimbau ajustado sem cada artefato (Kaggle/Colab); retomável, 1 processo por GPU")
    s.add_argument("--out", required=True, help="diretório das saídas")
    s.add_argument("--phase", choices=["principal", "placebo", "inversao"], default="principal", help="placebo exige a fase principal completa")
    s.add_argument("--max-hours", type=float, default=11.0, help="não inicia tarefa que estoure este orçamento")
    s.add_argument("--only", nargs="*", help="ids de tarefas (padrão: todas da fase)")
    s.add_argument("--worker", default="w0", help="nome deste processo (reservas em <out>/claims)")
    s.add_argument("--weights", choices=["fp16", "fp32", "nao"], default="fp16", help="precisão dos pesos gravados em <out>/pesos")
    s.add_argument("--limit", type=int, help="itens por parte, para testar o ambiente (só com --exploratory)")
    s.add_argument("--exploratory", action="store_true", help="modo EXPLORATÓRIO (não confirmatório)")
    s.set_defaults(func=_cmd_e3g)
    s = sub.add_parser("e3g-jobs", help="Adendo A10, parte G: lista as tarefas de uma fase (na fase placebo, aplica a regra do §4.2)")
    s.add_argument("--out", required=True)
    s.add_argument("--phase", choices=["principal", "placebo", "inversao"], default="principal")
    s.set_defaults(func=_cmd_e3g)
    s = sub.add_parser("e3g-analysis", help="Adendo A10, parte G: verificação, decisões H4a–H4d·G e leituras (CPU)")
    s.add_argument("--src", required=True, help="diretório baixado da GPU (contém jobs/)")
    s.add_argument("--exploratory", action="store_true", help="roda sem o portão (resultados NÃO confirmatórios)")
    s.set_defaults(func=_cmd_e3g)

    ph = sub.add_parser("prereg-hashes", help="imprime os valores para congelar o pré-registro (ou um adendo)")
    ph.add_argument("--rep", help="inclui pesos e embeddings da representação (adendos)")
    ph.add_argument("--a2", action="store_true", help="imprime os hashes dos artefatos lidos pelo adendo A2")
    ph.add_argument("--a3", action="store_true", help="imprime os hashes dos artefatos locais lidos pelo adendo A3")
    ph.add_argument("--a4", action="store_true", help="imprime os hashes dos artefatos lidos pelo adendo A4")
    ph.add_argument("--a5", action="store_true", help="imprime os hashes dos artefatos lidos pelo adendo A5")
    ph.add_argument("--a6", action="store_true", help="imprime os hashes dos artefatos lidos pelo adendo A6")
    ph.add_argument("--a7", action="store_true", help="imprime os hashes dos artefatos lidos pelo adendo A7")
    ph.add_argument("--a8", action="store_true", help="imprime os hashes dos artefatos lidos pelo adendo A8")
    ph.add_argument("--a9", action="store_true", help="imprime os hashes dos artefatos lidos pelo adendo A9")
    ph.add_argument("--e3", action="store_true", help="imprime os hashes dos artefatos lidos pelo adendo A10 (Estudo 3)")
    ph.add_argument("--e3g", action="store_true", help="imprime os hashes de dados, textos e artefatos da parte G do A10")
    ph.set_defaults(func=_cmd_prereg_hashes)
    return p


def _cmd_prereg_hashes(args, paths: Paths) -> None:
    """Valores a copiar para projeto/preregistro.yaml no momento do congelamento."""
    from datetime import UTC, datetime

    from provbias.utils.hashing import sha256_file
    from provbias.utils.manifest import git_state

    g = git_state(paths.root)
    if g["dirty"]:
        log.warning("Árvore git suja: faça commit antes de congelar (frozen_commit deve ser reproduzível).")
    print(f"frozen_utc: \"{datetime.now(UTC).isoformat(timespec='seconds')}\"")
    print(f"frozen_commit: {g['commit']}")
    print(f"corpus_sha256: {sha256_file(paths.corpus)}")
    print(f"splits_sha256: {sha256_file(paths.splits)}")
    if args.rep:
        from provbias.encoders.common import embedding_files
        from provbias.encoders.embed import embeddings_dir
        from provbias.utils.io import read_json

        meta = read_json(embeddings_dir(paths, args.rep) / "meta.json")
        print(f"weights_sha256: {meta['weights_sha256']}")
        print("embeddings_sha256:")
        for f in embedding_files(paths, args.rep):
            print(f"  {f.name}: {sha256_file(f)}")
    if getattr(args, "a3", False):
        from provbias.a3.common import local_artifacts

        print("artifacts_sha256:")
        for name, f in local_artifacts(paths).items():
            print(f"  {name}: {sha256_file(f)}")
    if getattr(args, "a4", False):
        from provbias.a4.common import artifacts as a4_artifacts

        print("artifacts_sha256:")
        for name, f in a4_artifacts(paths, load_params(paths)).items():
            print(f"  {name}: {sha256_file(f)}")
    if getattr(args, "a5", False):
        import pandas as pd

        from provbias.a3.common import CONTENT_KEYS, content_sha256
        from provbias.a5.common import artifacts as a5_artifacts
        from provbias.a5.common import folds_for

        prm = load_params(paths)
        print("content_sha256:")
        for n, k in CONTENT_KEYS.items():
            print(f"  {n}: {content_sha256(paths.processed / n, k)}")
        print("artifacts_sha256:")
        for name, f in a5_artifacts(paths, prm, folds_for(prm, pd.read_parquet(paths.splits))).items():
            print(f"  {name}: {sha256_file(f)}")
    if getattr(args, "a6", False):
        from provbias.a6.common import artifacts as a6_artifacts

        print("artifacts_sha256:")
        for name, f in a6_artifacts(paths, load_params(paths)).items():
            print(f"  {name}: {sha256_file(f)}")
    if getattr(args, "a7", False):
        from provbias.a7.common import artifacts as a7_artifacts

        print("artifacts_sha256:")
        for name, f in a7_artifacts(paths, load_params(paths)).items():
            print(f"  {name}: {sha256_file(f)}")
    if getattr(args, "a8", False):
        from provbias.a3.common import CONTENT_KEYS, content_sha256
        from provbias.a8.common import artifacts as a8_artifacts

        print("content_sha256:")
        for n, k in CONTENT_KEYS.items():
            print(f"  {n}: {content_sha256(paths.processed / n, k)}")
        print("artifacts_sha256:")
        for name, f in a8_artifacts(paths, load_params(paths)).items():
            print(f"  {name}: {sha256_file(f)}")
    if getattr(args, "a9", False):
        from provbias.a3.common import CONTENT_KEYS, content_sha256
        from provbias.a9.common import a9_paths
        from provbias.a9.common import artifacts as a9_artifacts

        p9 = a9_paths(paths)
        for n, f in (("corpus.parquet", p9.corpus), ("splits.parquet", p9.splits)):
            print(f"A9 {n}: file {sha256_file(f)} content {content_sha256(f, CONTENT_KEYS[n])}")
        print("artifacts_sha256:")
        for name, f in a9_artifacts(paths, load_params(paths)).items():
            print(f"  {name}: {sha256_file(f)}")
    if getattr(args, "e3", False):
        from provbias.e3.common import artifacts as e3_artifacts

        print("artifacts_sha256:")
        for name, f in e3_artifacts(paths, load_params(paths)).items():
            print(f"  {name}: {sha256_file(f)}")
    if getattr(args, "e3g", False):
        from provbias.a3.common import content_sha256
        from provbias.e3g.common import artifacts as e3g_artifacts
        from provbias.e3g.common import data_files, texts_sha256, used_conditions

        params = load_params(paths)
        print("content_sha256:")
        for name, (f, keys) in data_files(paths).items():
            print(f"  {name}: {content_sha256(f, keys)}")
        print("texts_sha256:")
        for name, h in texts_sha256(paths, used_conditions(params)).items():
            print(f"  {name}: {h}")
        print("artifacts_sha256:")
        for name, f in e3g_artifacts(paths, params).items():
            print(f"  {name}: {sha256_file(f)}")
    if args.a2:
        from provbias.e4.common import artifacts

        print("artifacts_sha256:")
        for name, f in artifacts(paths, load_params(paths)["a2"]["representation"]).items():
            print(f"  {name}: {sha256_file(f)}")


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    setup_logging(args.log_level)
    paths = Paths.discover()
    try:
        args.func(args, paths)
    except Exception:
        log.exception("Estágio '%s' falhou", args.cmd)
        sys.exit(1)


if __name__ == "__main__":
    main()

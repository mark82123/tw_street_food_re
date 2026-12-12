"""一次跑完離線管線：TFDA → 前處理／營養估算 → CLIP 向量 →（選用）評估。

    python -m food.build            # 不含爬蟲；爬蟲請先執行 python -m food.crawl
    python -m food.build --eval
"""
import argparse

from . import embed, preprocess, tfda


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--eval", action="store_true", help="建完後執行離線評估")
    ap.add_argument("--model", default=None)
    args = ap.parse_args()
    tfda.build()
    recipes = preprocess.run()
    embed.build(args.model, recipes)
    if args.eval:
        from . import evaluate
        evaluate.run([args.model or embed.config.CLIP_MODEL])


if __name__ == "__main__":
    main()

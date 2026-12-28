"""Run the open-source AlphaLens Modified factor research server."""
import argparse, os, uvicorn

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8765)
    p.add_argument("--data-dir", default=None, help="Path to multifactor-research/data directory")
    args = p.parse_args()
    if args.data_dir:
        os.environ["FACTORMINING_MULTIFACTOR_DATA_DIR"] = args.data_dir
    uvicorn.run("generation_two.server.oss_app:app", host=args.host, port=args.port)

if __name__ == "__main__":
    main()

"""`ledgerlens` command line. Subcommands are filled in as modules are migrated from rag-mastery."""
import argparse


def main() -> None:
    parser = argparse.ArgumentParser(prog="ledgerlens")
    sub = parser.add_subparsers(dest="cmd", required=True)
    ingest = sub.add_parser("ingest", help="download and index 10-K filings for tickers")
    ingest.add_argument("tickers", nargs="+")
    ingest.add_argument("--years", type=int, default=2)
    sub.add_parser("serve", help="run the API")
    sub.add_parser("eval", help="run the golden-set regression gate")
    args = parser.parse_args()
    raise SystemExit(f"'{args.cmd}' is not migrated yet")


if __name__ == "__main__":
    main()

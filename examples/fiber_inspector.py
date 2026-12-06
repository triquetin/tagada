"""Launch the interactive fiber inspector in the browser.

Dataset, plateau search and scales are chosen in the app; command-line
arguments only pre-fill the form.

  uv run python examples/fiber_inspector.py [shards] [--rep NAME] [--metric cosine]
"""

import argparse
import socket
import threading
import webbrowser

from tagada.inspector import create_shell_app


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("shards", nargs="?", default="")
    p.add_argument("--rep", default=None, help="pre-select a representation")
    p.add_argument("--metric", default="cosine",
                   choices=["cosine", "euclidean"])
    p.add_argument("--limit", type=int, default=None)
    p.add_argument("--port", type=int, default=0,
                   help="0 (default) = pick a free port automatically")
    p.add_argument("--no-browser", action="store_true",
                   help="do not open the app in the default browser")
    p.add_argument("--session", default=None,
                   help="restore a saved session (name or .tgsession path; "
                        "'autosave' = the last search/load)")
    args = p.parse_args(argv)

    payload = None
    if args.session:
        from tagada.inspector import read_session

        payload = read_session(args.session)
        ds = payload["dataset"]
        args.shards, args.rep = ds["shards"], ds["rep"]
        args.metric, args.limit = ds["metric"], ds.get("limit")
    app = create_shell_app(default_shards=args.shards, default_rep=args.rep,
                           default_metric=args.metric,
                           default_limit=args.limit)
    if payload is not None:
        app._tagada_session.start_restore_session(payload)
        print(f"restoring session '{payload['name']}' "
              f"(saved {payload['saved_at']})")
    port = args.port
    if port == 0:
        s = socket.socket()
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
        s.close()
    url = f"http://127.0.0.1:{port}"
    print(f"open {url}")
    if not args.no_browser:
        threading.Timer(1.0, lambda: webbrowser.open(url)).start()
    app.run(host="127.0.0.1", port=port, debug=False)


if __name__ == "__main__":
    main()

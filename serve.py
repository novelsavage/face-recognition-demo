"""Serve index.html at http://localhost:8000. Press Ctrl+C to stop."""

from argparse import ArgumentParser
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
import webbrowser


class Handler(SimpleHTTPRequestHandler):
    def end_headers(self):
        # この2つのヘッダーがあると、ブラウザが複数スレッドで推論できるようになり、
        # 1コマの処理が速くなる（手元の計測では約7コマ/秒から約10コマ/秒）。
        self.send_header("Cross-Origin-Opener-Policy", "same-origin")
        self.send_header("Cross-Origin-Embedder-Policy", "require-corp")
        # index.html を書き換えたら、再読み込みですぐ反映されるようにする
        # （これがないと、ブラウザが古いファイルを使い回すことがある）。
        self.send_header("Cache-Control", "no-cache")
        super().end_headers()


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--no-browser", action="store_true", help="do not open the browser")
    args = parser.parse_args()

    # カメラは localhost なら https でなくても使える。
    # モデル・ライブラリ・フォントはすべてこのフォルダから配るので、インターネットは要らない。
    handler = partial(Handler, directory=Path(__file__).resolve().parent)
    server = ThreadingHTTPServer(("127.0.0.1", args.port), handler)
    url = f"http://localhost:{args.port}/"
    print(f"Serving {url}  (Ctrl+C to stop)")
    if not args.no_browser:
        webbrowser.open(url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    main()

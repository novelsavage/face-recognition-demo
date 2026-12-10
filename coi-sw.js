// GitHub Pages のように、サーバー側でヘッダーを付けられない場所のための Service Worker。
// 1. すべてのレスポンスに COOP と COEP のヘッダーを付け直す。これでブラウザが複数スレッドで推論できる
//    （serve.py が付けているのと同じヘッダー）。
// 2. モデル、onnxruntime-web、フォントは大きくてめったに変わらないので、ブラウザに保存して2回目から使い回す。
//    これらのファイルを差し替えたら、CACHE の番号を上げる（古い保存分は次に開いたときに消える）。

const CACHE = "face-id-studio-v1";
const PINNED = /\/(models|vendor|fonts)\//;

self.addEventListener("install", () => self.skipWaiting());

self.addEventListener("activate", event => {
  event.waitUntil((async () => {
    for (const key of await caches.keys()) if (key !== CACHE) await caches.delete(key);
    await self.clients.claim();
  })());
});

function isolate(response) {
  // 中身が見えないレスポンス（他のサイトのもの）は、そのまま返すしかない。
  if (response.status === 0) return response;
  const headers = new Headers(response.headers);
  headers.set("Cross-Origin-Opener-Policy", "same-origin");
  headers.set("Cross-Origin-Embedder-Policy", "require-corp");
  return new Response(response.body, { status: response.status, statusText: response.statusText, headers });
}

self.addEventListener("fetch", event => {
  const request = event.request;
  const url = new URL(request.url);
  if (request.method !== "GET" || url.origin !== self.location.origin) return;

  event.respondWith((async () => {
    if (!PINNED.test(url.pathname)) return isolate(await fetch(request));

    const cache = await caches.open(CACHE);
    const saved = await cache.match(request);
    if (saved) return isolate(saved);
    const response = await fetch(request);
    // 保存は裏で進め、ページには読み込み中の進み具合がそのまま見えるようにする。
    if (response.ok) event.waitUntil(cache.put(request, response.clone()));
    return isolate(response);
  })());
});

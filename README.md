# Face ID Studio

Webカメラの映像から顔を見つけ、登録した人の名前と類似度を表示する、プログラミング授業向けのデモです。
OpenCV だけで動き、写真1枚から人を登録できます。

![宇宙飛行士の写真で本人と判定された画面](screenshots/recognized.png)

左は、登録した写真を12度回転させて暗くした別の写真です。
顔の枠の上に名前と類似度（0.96）、下に特徴ベクトルを色の帯にしたものが出ます。
右上はモデルに実際に入る顔で、傾きが補正されてまっすぐになっています。
右下のバーは登録者ごとの類似度で、白い縦線がしきい値です。

## 動かし方

[uv](https://docs.astral.sh/uv/) を使う場合は、次のコマンドで起動します。

```bash
uv run python face_demo.py
```

uv を使わない場合は、OpenCV を入れてから起動します。

```bash
pip install "opencv-python<5"
python face_demo.py
```

起動後のキー操作は次のとおりです。

- **R**：映っている一番大きい顔を登録する。名前はターミナルで入力する
- **C**：登録した人を全員消す
- **Q** または **Esc**：終了する

## 登録した人を保存する

何も付けずに起動すると、登録した人は終了と同時に消えます。
`--people` を付けると、そのファイルから登録者を読み込み、登録や削除のたびに書き出します。

```bash
uv run python face_demo.py --people people.npz
```

保存されるのは名前と128個の数値だけで、顔写真は保存しません。
ただし、この数値も顔から計算した生体情報なので、本人の同意を得て登録し、使い終わったらファイルを消してください。
`.gitignore` で `*.npz` を除外してあるので、誤ってコミットすることはありません。

写真から登録することもできます。
`--people` と組み合わせると、その結果も保存されます。

```bash
uv run python face_demo.py --people people.npz --enroll Alice=alice.jpg --enroll Bob=bob.jpg
```

## その他のオプション

- `--image PATH`：カメラの代わりに写真1枚を判定する
- `--threshold 0.363`：同じ人とみなす類似度のしきい値を変える
- `--device 1`：別のカメラを使う
- `--save out.png`：最後の画面を画像に保存する
- `--no-window` と `--seconds 3`：ウィンドウを出さずに数秒動かす（動作確認用）

## 仕組み

顔認識は、検出と識別の2段階に分かれています。

1. **検出**：YuNet が画像のどこに顔があるかを探し、枠と5点の目印（両目、鼻、口の両端）を返します。YOLO の物体検出と同じ役割です。
2. **識別**：SFace が、目印を基準にまっすぐ揃えた112×112の顔を128個の数値（**特徴ベクトル**）に変えます。

登録した人の特徴ベクトルとのコサイン類似度が0.363以上なら、同じ人と判定します。
同じ人の顔ほど特徴ベクトルの向きが近くなるようにモデルが事前に学習してあるので、新しい人を登録するときに学習し直す必要はありません。

しきい値を上げると本人を弾きやすくなり、下げると別人を通しやすくなります。

![しきい値を0.99に上げて同じ写真が Unknown になった画面](screenshots/unknown.png)

## モデルとライセンス

`models/` の2つのモデルは [OpenCV Zoo](https://github.com/opencv/opencv_zoo) から取得したものです。

- `face_detection_yunet_2023mar.onnx`：YuNet、MIT License（[LICENSE-yunet](models/LICENSE-yunet)）
- `face_recognition_sface_2021dec.onnx`：SFace、Apache License 2.0（[LICENSE-sface](models/LICENSE-sface)）

スクリーンショットの写真は、scikit-image に収録されている NASA の宇宙飛行士 Eileen Collins の写真（パブリックドメイン）です。

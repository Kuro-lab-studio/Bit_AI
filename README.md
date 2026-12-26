# Bit AI

独自AIサービスの開発基盤です。現在のチャット応答はフロントエンド内のデモ処理であり、外部AIモデル・推論APIには接続しません。バックエンドには、独自Tokenizerとランダム初期化する独自Transformerを実装しています。モデル学習・チャット推論のAPI接続は未実装です。

## 構成

- `backend/`: FastAPI、ヘルスチェック、設定・ログ・エラー処理、AIモジュールの契約とテスト
- `frontend/`: Next.js / TypeScript のレスポンシブなチャット画面と基本テスト

## 必要環境

- Python 3.11 以上
- Node.js 20.9 以上、npm

## バックエンド

```powershell
cd backend
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m uvicorn app.main:app --reload
```

API は `http://127.0.0.1:8000`、ヘルスチェックは `http://127.0.0.1:8000/api/v1/health` です。`BIT_AI_LOG_LEVEL` でログレベル、`BIT_AI_CORS_ORIGINS` で許可するフロントエンドオリジン（カンマ区切り）を設定できます。既定の CORS オリジンは `http://localhost:3000` です。

### 独自Tokenizer

Tokenizer は `backend/app/ai/tokenizer.py` に実装した文字単位方式です。自分で用意した文章のみから語彙を作り、語彙サイズには PAD/UNK/BOS/EOS の4トークンも含まれます。未知の文字は UNK に変換されます。Unicodeは正規化せずコードポイントのまま保持するため、結合文字や複数コードポイントの絵文字も入力と同じ文字列に復元します。語彙の保存先ディレクトリは自動作成され、読み込み時にはUTF-8/JSON形式・特殊トークン・重複・文字単位形式・サイズ上限を検証します。

```python
from app.ai.tokenizer import BitTokenizer

tokenizer = BitTokenizer(vocab_size=512).fit(
    ["こんにちは、Bit AI!", "独自の文章から語彙を学習します。"]
)
token_ids = tokenizer.encode("こんにちは", add_special_tokens=True)
text = tokenizer.decode(token_ids, skip_special_tokens=True)

tokenizer.save_vocabulary("bit_ai_vocabulary.json")
restored = BitTokenizer.load_vocabulary("bit_ai_vocabulary.json")
assert restored.decode(restored.encode("こんにちは")) == "こんにちは"
```

`fit` は指定した文章から語彙を再構築します。学習済み語彙の同梱・流用はありません。将来のBPE移行に備え、分割処理を `_tokenize` に分離し、語彙ファイルには形式バージョンと方式を記録しています。

## Transformer設計

承認済み設計に基づき、`backend/app/ai/model.py` にTransformerを実装しています。以下の構成で、外部モデルの重みを読み込まず、初期化時に各層の重みを新たに生成します。

1. 入力ID `[batch, sequence]` を Token Embedding で `[batch, sequence, hidden_size]` に変換。
2. 学習可能な Positional Embedding を加算し、最大長を `max_sequence_length` で制限。
3. Pre-LayerNorm 構成の各ブロックで、Causal Multi-Head Self-Attention と Feed Forward Network をそれぞれ残差接続。Attention は Q/K/V を `num_heads` に分割し、`hidden_size` が `num_heads` で割り切れることを設定時に検証。
4. Attention の未来位置（key position > query position）をマスクし、各位置が未来のトークンを参照できないようにする。
5. Feed Forward Network は `hidden_size → intermediate_size → hidden_size`、活性化は GELU、各ブロックに設定可能な Dropout を適用。
6. 最終 Layer Normalization と Language Model Head で `[batch, sequence, vocab_size]` の logits を出力。各モデル構築時に重みをランダム初期化し、外部重みを読み込まない。

`BitAIConfig.from_tokenizer(tokenizer)` は語彙数から設定を作成し、`validate_tokenizer(tokenizer)` はモデル設定とTokenizerの語彙サイズ不一致を拒否します。デフォルトの `intermediate_size` は `4 * hidden_size`、Dropout は `0.1` です。

### Transformerテスト内容

- CPUで `[batch, sequence] → [batch, sequence, vocab_size]` の形状と最大長境界をテスト。
- Embedding の出力形状、位置埋め込み、各Attention Headの形状をテスト。
- Causal mask の上三角が遮断され、未来トークンの変更が過去位置の出力に影響しないことをテスト。
- 順方向計算の有限値、逆伝播、全パラメータの勾配が存在し有限であることをテスト。
- パラメータがランダム初期化され、別モデル間で独立していることをテスト。

Tokenizerとモデルを作成するときは同じTokenizerを渡し、語彙サイズの不一致を構築時に拒否します。`BitAIConfig.from_tokenizer(tokenizer)` で設定を作成できます。学習ループ、チェックポイント読み込み、推論APIへの接続は含みません。

バックエンドとAIモジュールのテスト:

```powershell
python -m pytest
```

## フロントエンド

別のターミナルで実行します:

```powershell
cd frontend
npm install
npm run dev
```

チャット画面は `http://localhost:3000` で開きます。フロントエンドのテストと本番ビルド:

```powershell
npm test
npm run build
```

チャット画面の返信はローカルのデモ応答です。外部APIへ送信する処理や、学習済みモデルの読み込みはありません。モデル学習を追加する際は、独自データ、独自の学習手順、およびそのテストを別途用意してください。

const MODE_RULES = [
  { id: "fast", score: 5, pattern: /短く|簡潔|一言|すぐに|即答|要点だけ|quick|brief|concise|short answer/i },
  { id: "research", score: 7, pattern: /最新|現在の|今日の|今週の|調べて|調査して|出典|ソース|引用|根拠を探|research|latest|current|sources|citations/i },
  { id: "coding", score: 9, pattern: /コード|プログラム|実装|デバッグ|バグ|エラー|javascript|typescript|python|html|css|sql|api|コードレビュー|プルリク|\bbug\b|\bdebug\b|\bcode\b/i },
  { id: "math", score: 9, pattern: /数学|計算|方程式|微分|積分|確率|統計|証明|数式|平方根|\bsolve\b|\bequation\b|\d\s*[+*/=^-]\s*\d/i },
  { id: "translation", score: 9, pattern: /翻訳|訳して|英語に|日本語に|中国語に|translate|translation/i },
  { id: "writing", score: 8, pattern: /文章|文面|メール|記事|ブログ|作文|書いて|作成して|添削|校正|キャッチコピー|紹介文|依頼文|write|draft|email|article|blog|proofread/i },
  { id: "summary", score: 8, pattern: /要約|まとめて|要点|短くまとめ|概要|summari[sz]e|summary|tldr/i },
  { id: "analysis", score: 7, pattern: /分析|比較|評価して|原因|根拠|利点|欠点|メリット|デメリット|違い|analy[sz]e|compare|evaluate|pros and cons/i },
  { id: "planning", score: 7, pattern: /計画|予定|スケジュール|ロードマップ|手順|進め方|実行計画|plan|schedule|roadmap/i },
  { id: "learning", score: 7, pattern: /教えて|解説|わかりやすく|勉強|学習|理解|初心者|とは何|どういう意味|how does|explain|teach|learn/i },
  { id: "deep", score: 6, pattern: /詳しく|深く|徹底的|掘り下げ|詳細に|deep dive|in depth|comprehensive/i },
  { id: "creative", score: 8, pattern: /アイデア|発想|物語|小説|詩|ネーミング|創作|考案|creative|brainstorm/i },
  { id: "business", score: 8, pattern: /ビジネス|事業|売上|マーケティング|顧客|市場|収益|起業|business|marketing/i },
  { id: "data", score: 9, pattern: /データ|csv|グラフ|可視化|傾向|集計|数値|dataset|chart|visuali[sz]e/i },
  { id: "presentation", score: 9, pattern: /プレゼン|スライド|発表資料|構成案|presentation|slides/i },
  { id: "consultation", score: 6, pattern: /相談|悩み|困って|どうすれば|アドバイス|decision|advice/i },
  { id: "perspectives", score: 8, pattern: /複数の視点|立場から|賛否|両面|perspectives|different viewpoints/i },
  { id: "critical", score: 8, pattern: /批判的|反論|検証|欠陥|矛盾|リスク評価|critique|verify|counterargument/i },
  { id: "strategy", score: 8, pattern: /戦略|戦術|優先順位|達成目標|strategy|prioriti[sz]e|go.to.market/i },
  { id: "simulation", score: 8, pattern: /シミュレーション|想定|what if|scenario|simulate/i },
  { id: "deep_dive", score: 8, pattern: /深掘り|体系的|詳細分析|deep dive|deeply explore/i },
  { id: "brainstorm", score: 8, pattern: /ブレインストーミング|アイデア出し|案をたくさん|brainstorm/i },
];

export function parseAutoModes(output, allowedModeIds) {
  if (typeof output !== "string" || !Array.isArray(allowedModeIds)) return null;
  const match = output.match(/\{[\s\S]*\}/);
  if (!match) return null;

  try {
    const parsed = JSON.parse(match[0]);
    if (!parsed || !Array.isArray(parsed.modes) || parsed.modes.length < 1 || parsed.modes.length > 2) {
      return null;
    }
    const allowed = new Set(allowedModeIds);
    const selected = [];
    for (const mode of parsed.modes) {
      if (typeof mode !== "string" || mode === "auto" || !allowed.has(mode) || selected.includes(mode)) {
        return null;
      }
      selected.push(mode);
    }
    return selected;
  } catch {
    return null;
  }
}

export function heuristicAutoModes(message, allowedModeIds) {
  const allowed = new Set(Array.isArray(allowedModeIds) ? allowedModeIds : []);
  const input = typeof message === "string" ? message : "";
  const matches = MODE_RULES
    .filter(rule => allowed.has(rule.id) && rule.pattern.test(input))
    .map((rule, index) => ({ id: rule.id, score: rule.score, index }))
    .sort((left, right) => right.score - left.score || left.index - right.index)
    .slice(0, 2)
    .map(rule => rule.id);

  if (matches.length > 0) return matches;
  return allowed.has("normal") ? ["normal"] : [];
}


import { useEffect, useState } from "react";
import {
  LayoutDashboard,
  MessageSquareText,
  ChartNoAxesCombined,
  History,
  LoaderCircle,
  Menu,
  X,
  Trash2,
  ArrowRight,
} from "lucide-react";

// Quantized DistilBERT ONNX model hosted on Hugging Face Hub (runs in-browser)
const MODEL_ID = "Rishi12032006/Sentiment-Distillbert";

const SAMPLE_PROMPTS = [
  {
    label: "Positive review",
    text: "I absolutely love this product! Best purchase I have made all year.",
  },
  {
    label: "Negative complaint",
    text: "This is terrible, completely broken and a huge waste of money.",
  },
  {
    label: "Neutral update",
    text: "The package arrived on Tuesday at 3 PM.",
  },
  {
    label: "Social tweet",
    text: "@vercel deployment is working smoothly! #AI #NLP https://vercel.com",
  },
];

// Reuse and lazy-load the browser pipeline across predictions
let classifierPromise;

const getClassifier = (onProgress) => {
  if (!classifierPromise) {
    classifierPromise = (async () => {
      const { pipeline } = await import("@huggingface/transformers");
      return pipeline("text-classification", MODEL_ID, {
        dtype: "q8",
        progress_callback: (info) => {
          if (
            onProgress &&
            typeof info?.progress === "number" &&
            (!info.file || info.file.endsWith(".onnx"))
          ) {
            onProgress(Math.min(100, Math.round(info.progress)));
          }
        },
      });
    })().catch((error) => {
      classifierPromise = null;
      throw error;
    });
  }

  return classifierPromise;
};

const cleanText = (value) =>
  String(value)
    .replace(/https?:\/\/\S+|www\.\S+/gi, "")
    .replace(/@\w+/g, "")
    .replace(/#/g, "")
    .replace(/&amp;|&lt;|&gt;/g, " ")
    .replace(/[^A-Za-z0-9\s'.,!?]/g, " ")
    .replace(/\s+/g, " ")
    .trim();

const navigation = [
  { name: "Overview", icon: LayoutDashboard },
  { name: "Sentiment Analyser", icon: MessageSquareText },
  { name: "Analytics", icon: ChartNoAxesCombined },
  { name: "History", icon: History },
];

const formatSentiment = (value = "") =>
  value.charAt(0).toUpperCase() + value.slice(1);

const percentage = (value) =>
  `${(Number(value) * 100).toFixed(2)}%`;

const StatCard = ({ label, value, description }) => (
  <div className="bg-[#111] border border-white/10 rounded-xl p-6 hover:border-white/25 transition-colors">
    <p className="text-sm text-neutral-500">{label}</p>
    <h3 className="text-3xl font-semibold mt-4">{value}</h3>
    <p className="text-xs text-neutral-600 mt-2">{description}</p>
  </div>
);

const ProbabilityBars = ({ probabilities }) => (
  <div className="space-y-5">
    {Object.entries(probabilities || {}).map(([name, value]) => (
      <div key={name}>
        <div className="flex justify-between text-sm mb-2">
          <span className="text-neutral-300">
            {formatSentiment(name)}
          </span>
          <span className="font-medium">{percentage(value)}</span>
        </div>

        <div className="h-2 bg-[#292929] rounded-full overflow-hidden">
          <div
            className="h-full bg-white rounded-full transition-all duration-700"
            style={{
              width: `${Math.min(100, Math.max(0, Number(value) * 100))}%`,
            }}
          />
        </div>
      </div>
    ))}
  </div>
);

const HistoryItem = ({ item, onOpen }) => (
  <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-4 border-b border-white/10 py-5 last:border-0">
    <div className="min-w-0">
      <p className="text-sm font-medium">
        {formatSentiment(item.sentiment)}
        <span className="text-neutral-500 font-normal ml-3">
          {percentage(item.score)} confidence
        </span>
      </p>

      <p className="text-sm text-neutral-500 mt-2 line-clamp-2">
        {item.original_text}
      </p>

      <p className="text-xs text-neutral-600 mt-2">
        {new Date(item.timestamp).toLocaleString()}
      </p>
    </div>

    <button
      onClick={() => onOpen(item)}
      className="flex items-center gap-2 text-xs text-neutral-300 hover:text-white shrink-0"
    >
      View result <ArrowRight size={14} />
    </button>
  </div>
);

function App() {
  const [active, setActive] = useState("Overview");
  const [sidebarOpen, setSidebarOpen] = useState(false);
  const [text, setText] = useState("");
  const [result, setResult] = useState(null);
  const [loading, setLoading] = useState(false);
  const [modelProgress, setModelProgress] = useState(null);
  const [error, setError] = useState("");

  const [history, setHistory] = useState(() => {
    try {
      return JSON.parse(localStorage.getItem("sentimentHistory")) || [];
    } catch {
      return [];
    }
  });

  useEffect(() => {
    localStorage.setItem("sentimentHistory", JSON.stringify(history));
  }, [history]);

  const total = history.length;

  const counts = {
    positive: history.filter((x) => x.sentiment === "positive").length,
    negative: history.filter((x) => x.sentiment === "negative").length,
    neutral: history.filter((x) => x.sentiment === "neutral").length,
  };

  const averageConfidence =
    total > 0
      ? history.reduce((sum, item) => sum + Number(item.score), 0) / total
      : 0;

  // IN-BROWSER DISTILBERT ONNX SENTIMENT ANALYSIS
  const analyseSentiment = async () => {
    const trimmed = text.trim();
    if (!trimmed) {
      setError("Please enter some text to analyse.");
      return;
    }

    setLoading(true);
    setError("");
    setResult(null);

    try {
      const classifier = await getClassifier((pct) => setModelProgress(pct));
      setModelProgress(null);

      const cleaned = cleanText(trimmed) || trimmed;
      const scores = await classifier(cleaned, { top_k: null });

      if (!Array.isArray(scores) || scores.length === 0) {
        throw new Error("Invalid response received from the model.");
      }

      const probabilities = { negative: 0, neutral: 0, positive: 0 };
      for (const item of scores) {
        if (item?.label) {
          probabilities[item.label.toLowerCase()] = Number(
            Number(item.score).toFixed(4)
          );
        }
      }

      const top = scores[0];
      const prediction = {
        original_text: trimmed,
        cleaned_text: cleaned,
        sentiment: top.label.toLowerCase(),
        score: Number(Number(top.score).toFixed(4)),
        probabilities,
        id: `${Date.now()}-${Math.random()}`,
        timestamp: new Date().toISOString(),
      };

      setResult(prediction);
      setHistory((previous) => [prediction, ...previous]);
    } catch (err) {
      console.error("Browser inference error:", err);

      setError(
        err.message || "Unable to load or run the model. Please try again."
      );
    } finally {
      setLoading(false);
      setModelProgress(null);
    }
  };

  const clearHistory = () => {
    if (window.confirm("Delete all saved analysis history?")) {
      setHistory([]);
      setResult(null);
    }
  };

  const openHistoryItem = (item) => {
    setText(item.original_text);
    setResult(item);
    setActive("Sentiment Analyser");
  };

  const changePage = (page) => {
    setActive(page);
    setSidebarOpen(false);
    setError("");
  };

  return (
    <div className="min-h-screen bg-[#090909] text-white flex">

      {/* SIDEBAR */}
      <aside
        className={`fixed md:static inset-y-0 left-0 z-50 w-64 bg-[#0e0e0e] border-r border-white/10 p-6 flex flex-col transition-transform duration-300 ${
          sidebarOpen
            ? "translate-x-0"
            : "-translate-x-full md:translate-x-0"
        }`}
      >
        <div className="flex justify-between items-center mb-12">
          <h1 className="text-xl font-bold tracking-tight">
            SENTIMENT<span className="text-neutral-500">.</span>
          </h1>

          <button
            className="md:hidden"
            onClick={() => setSidebarOpen(false)}
            aria-label="Close navigation"
          >
            <X size={20} />
          </button>
        </div>

        <p className="text-xs uppercase tracking-widest text-neutral-500 mb-4">
          Workspace
        </p>

        <nav className="space-y-2">
          {navigation.map((item) => {
            const Icon = item.icon;

            return (
              <button
                key={item.name}
                onClick={() => changePage(item.name)}
                className={`w-full flex items-center gap-3 px-4 py-3 rounded-lg text-sm transition-all ${
                  active === item.name
                    ? "bg-white text-black font-semibold"
                    : "text-neutral-400 hover:bg-white/5 hover:text-white"
                }`}
              >
                <Icon size={18} />
                {item.name}
              </button>
            );
          })}
        </nav>

        <div className="mt-auto border-t border-white/10 pt-5">
          <p className="text-xs text-neutral-600">POWERED BY</p>
          <p className="text-sm text-neutral-400 mt-2">
            DistilBERT Model
          </p>
          <p className="text-xs text-neutral-600 mt-1">
            Text Classification
          </p>
        </div>
      </aside>

      {/* MOBILE OVERLAY */}
      {sidebarOpen && (
        <div
          className="fixed inset-0 bg-black/70 z-40 md:hidden"
          onClick={() => setSidebarOpen(false)}
        />
      )}

      {/* MAIN */}
      <main className="flex-1 min-w-0">

        {/* HEADER */}
        <header className="h-20 border-b border-white/10 px-6 md:px-10 flex items-center justify-between">
          <div className="flex items-center gap-4">
            <button
              className="md:hidden"
              onClick={() => setSidebarOpen(true)}
              aria-label="Open navigation"
            >
              <Menu size={22} />
            </button>

            <div>
              <p className="text-sm text-neutral-500">
                Workspace / {active}
              </p>
              <h2 className="text-lg font-semibold">{active}</h2>
            </div>
          </div>
        </header>

        <section className="p-6 md:p-10 max-w-7xl mx-auto">

          {/* OVERVIEW PAGE */}
          {active === "Overview" && (
            <>
              <div className="mb-10">
                <p className="text-xs text-neutral-500 tracking-widest mb-3">
                  YOUR SENTIMENT WORKSPACE
                </p>

                <h1 className="text-3xl md:text-4xl font-semibold tracking-tight">
                  Overview
                </h1>

                <p className="text-neutral-500 mt-3">
                  Monitor and analyse the sentiment behind your text.
                </p>
              </div>

              <div className="grid grid-cols-1 sm:grid-cols-2 xl:grid-cols-4 gap-4 mb-8">
                <StatCard
                  label="Total Analyses"
                  value={total}
                  description="Saved predictions"
                />

                <StatCard
                  label="Positive"
                  value={counts.positive}
                  description="Positive predictions"
                />

                <StatCard
                  label="Negative"
                  value={counts.negative}
                  description="Negative predictions"
                />

                <StatCard
                  label="Neutral"
                  value={counts.neutral}
                  description="Neutral predictions"
                />
              </div>

              <div className="grid grid-cols-1 lg:grid-cols-2 gap-5">

                <div className="bg-[#111] border border-white/10 rounded-xl p-7">
                  <p className="text-sm text-neutral-500">
                    Average confidence
                  </p>

                  <h2 className="text-4xl font-semibold mt-4">
                    {percentage(averageConfidence)}
                  </h2>

                  <p className="text-xs text-neutral-600 mt-3">
                    Across all saved predictions
                  </p>
                </div>

                <div className="bg-[#111] border border-white/10 rounded-xl p-7">
                  <h3 className="font-semibold mb-3">
                    Start analysing
                  </h3>

                  <p className="text-sm text-neutral-500 mb-6">
                    Enter any text and let your DistilBERT model predict its sentiment.
                  </p>

                  <button
                    onClick={() => changePage("Sentiment Analyser")}
                    className="bg-white text-black px-6 py-3 rounded-lg text-sm font-semibold hover:bg-neutral-200 transition-colors"
                  >
                    Open Analyser <ArrowRight size={15} className="inline ml-2" />
                  </button>
                </div>
              </div>

              <div className="bg-[#111] border border-white/10 rounded-xl p-6 mt-6">
                <div className="flex justify-between items-center mb-4">
                  <h3 className="font-semibold">Recent Analyses</h3>

                  <button
                    onClick={() => changePage("History")}
                    className="text-xs text-neutral-400 hover:text-white"
                  >
                    View all →
                  </button>
                </div>

                {history.length === 0 ? (
                  <p className="text-sm text-neutral-600 py-10 text-center">
                    No predictions yet. Start by analysing some text.
                  </p>
                ) : (
                  history.slice(0, 3).map((item) => (
                    <HistoryItem
                      key={item.id}
                      item={item}
                      onOpen={openHistoryItem}
                    />
                  ))
                )}
              </div>
            </>
          )}

          {/* ANALYSER PAGE */}
          {active === "Sentiment Analyser" && (
            <>
              <div className="mb-10">
                <p className="text-xs text-neutral-500 tracking-widest mb-3">
                  TEXT CLASSIFICATION
                </p>

                <h1 className="text-3xl md:text-4xl font-semibold">
                  Sentiment Analyser
                </h1>

                <p className="text-neutral-500 mt-3">
                  Discover the sentiment behind any text using AI.
                </p>
              </div>

              <div className="bg-[#111] border border-white/10 rounded-xl p-6 md:p-8">
                <h3 className="font-semibold mb-2">Enter your text</h3>

                <p className="text-sm text-neutral-500 mb-5">
                  Your text will be processed by the DistilBERT model.
                </p>

                <div className="flex flex-wrap items-center gap-2 mb-4">
                  <span className="text-xs text-neutral-500 mr-1">
                    Try a sample:
                  </span>
                  {SAMPLE_PROMPTS.map((sample) => (
                    <button
                      key={sample.label}
                      type="button"
                      onClick={() => {
                        setText(sample.text);
                        setError("");
                      }}
                      className="bg-[#090909] border border-white/10 hover:border-white/30 text-neutral-300 hover:text-white rounded-full px-3 py-1.5 text-xs transition-colors"
                    >
                      {sample.label}
                    </button>
                  ))}
                </div>

                <textarea
                  value={text}
                  onChange={(e) => setText(e.target.value)}
                  onKeyDown={(e) => {
                    if (e.key === "Enter" && (e.ctrlKey || e.metaKey)) {
                      analyseSentiment();
                    }
                  }}
                  maxLength={2000}
                  placeholder="Type or paste your text here..."
                  className="w-full min-h-48 bg-[#090909] border border-white/10 rounded-lg p-5 text-sm text-white placeholder:text-neutral-600 outline-none focus:border-white/40 resize-y transition-colors"
                />

                <div className="flex flex-col sm:flex-row justify-between items-center gap-4 mt-5">
                  <span className="text-xs text-neutral-600">
                    {text.length} / 2,000 characters · Ctrl + Enter to analyse
                  </span>

                  <button
                    onClick={analyseSentiment}
                    disabled={loading || !text.trim()}
                    className="w-full sm:w-auto bg-white text-black px-7 py-3 rounded-lg text-sm font-semibold hover:bg-neutral-200 disabled:opacity-40 transition-colors flex items-center justify-center gap-2"
                  >
                    {loading ? (
                      <>
                        <LoaderCircle size={17} className="animate-spin" />
                        {modelProgress !== null
                          ? `Loading model (${modelProgress}%)...`
                          : "Analysing..."}
                      </>
                    ) : (
                      "Analyse Sentiment →"
                    )}
                  </button>
                </div>

                {error && (
                  <p className="mt-5 text-sm text-neutral-300 border border-white/20 bg-white/5 p-4 rounded-lg">
                    {error}
                  </p>
                )}
              </div>

              {result && (
                <div className="bg-[#111] border border-white/10 rounded-xl p-6 md:p-8 mt-6">
                  <p className="text-xs text-neutral-500 tracking-widest mb-3">
                    PREDICTION RESULT
                  </p>

                  <div className="flex flex-col sm:flex-row justify-between gap-5 mb-8">
                    <div>
                      <h2 className="text-3xl font-semibold">
                        {formatSentiment(result.sentiment)}
                      </h2>

                      <p className="text-sm text-neutral-500 mt-2">
                        Predicted sentiment
                      </p>
                    </div>

                    <div className="border border-white/10 rounded-lg p-4 min-w-36">
                      <p className="text-xs text-neutral-500">
                        Confidence
                      </p>

                      <p className="text-2xl font-semibold mt-2">
                        {percentage(result.score)}
                      </p>
                    </div>
                  </div>

                  <div className="mb-8">
                    <p className="text-sm text-neutral-400 mb-3">
                      Analysed text
                    </p>

                    <div className="bg-[#090909] border border-white/10 rounded-lg p-4 text-sm text-neutral-300 leading-relaxed">
                      {result.original_text}
                    </div>
                  </div>

                  <h3 className="text-sm font-semibold mb-6">
                    Probability distribution
                  </h3>

                  <ProbabilityBars probabilities={result.probabilities} />

                  <p className="text-xs text-neutral-600 mt-8 pt-5 border-t border-white/10">
                    Powered by DistilBERT
                  </p>
                </div>
              )}
            </>
          )}

          {/* ANALYTICS PAGE */}
          {active === "Analytics" && (
            <>
              <div className="mb-10">
                <p className="text-xs text-neutral-500 tracking-widest mb-3">
                  DATA INSIGHTS
                </p>

                <h1 className="text-3xl md:text-4xl font-semibold">
                  Analytics
                </h1>

                <p className="text-neutral-500 mt-3">
                  Explore the distribution of your model predictions.
                </p>
              </div>

              <div className="grid grid-cols-1 sm:grid-cols-3 gap-4 mb-6">
                <StatCard
                  label="Total Predictions"
                  value={total}
                  description="All saved analyses"
                />

                <StatCard
                  label="Average Confidence"
                  value={percentage(averageConfidence)}
                  description="Mean model confidence"
                />

                <StatCard
                  label="Most Common"
                  value={
                    total === 0
                      ? "—"
                      : formatSentiment(
                          Object.entries(counts).sort(
                            (a, b) => b[1] - a[1]
                          )[0][0]
                        )
                  }
                  description="Most frequent prediction"
                />
              </div>

              <div className="bg-[#111] border border-white/10 rounded-xl p-6 md:p-8">
                <h3 className="font-semibold">Sentiment Distribution</h3>

                <p className="text-sm text-neutral-500 mt-2 mb-8">
                  Number of predictions in each class.
                </p>

                {total === 0 ? (
                  <p className="text-sm text-neutral-600 text-center py-16">
                    No data available. Analyse some text first.
                  </p>
                ) : (
                  <div className="space-y-8">
                    {Object.entries(counts).map(([name, count]) => (
                      <div key={name}>
                        <div className="flex justify-between text-sm mb-3">
                          <span>{formatSentiment(name)}</span>

                          <span className="text-neutral-400">
                            {count} · {((count / total) * 100).toFixed(1)}%
                          </span>
                        </div>

                        <div className="h-3 bg-[#292929] rounded-full overflow-hidden">
                          <div
                            className="h-full bg-white rounded-full transition-all duration-700"
                            style={{
                              width: `${(count / total) * 100}%`,
                            }}
                          />
                        </div>
                      </div>
                    ))}
                  </div>
                )}
              </div>

              <div className="bg-[#111] border border-white/10 rounded-xl p-6 mt-6">
                <h3 className="font-semibold mb-5">
                  Prediction Confidence
                </h3>

                {total === 0 ? (
                  <p className="text-sm text-neutral-600 text-center py-8">
                    No confidence data available yet.
                  </p>
                ) : (
                  <div className="space-y-4">
                    {history.slice(0, 10).map((item) => (
                      <div key={item.id} className="flex items-center gap-4">
                        <span className="text-xs text-neutral-400 w-20">
                          {formatSentiment(item.sentiment)}
                        </span>

                        <div className="flex-1 h-2 bg-[#292929] rounded-full overflow-hidden">
                          <div
                            className="h-full bg-white rounded-full"
                            style={{
                              width: `${Number(item.score) * 100}%`,
                            }}
                          />
                        </div>

                        <span className="text-xs text-neutral-400 w-16 text-right">
                          {percentage(item.score)}
                        </span>
                      </div>
                    ))}
                  </div>
                )}
              </div>
            </>
          )}

          {/* HISTORY PAGE */}
          {active === "History" && (
            <>
              <div className="flex flex-col sm:flex-row sm:items-end justify-between gap-5 mb-10">
                <div>
                  <p className="text-xs text-neutral-500 tracking-widest mb-3">
                    SAVED PREDICTIONS
                  </p>

                  <h1 className="text-3xl md:text-4xl font-semibold">
                    Analysis History
                  </h1>

                  <p className="text-neutral-500 mt-3">
                    Review your previous sentiment analyses.
                  </p>
                </div>

                {total > 0 && (
                  <button
                    onClick={clearHistory}
                    className="flex items-center justify-center gap-2 border border-white/15 text-neutral-300 hover:bg-white hover:text-black px-5 py-3 rounded-lg text-sm transition-colors"
                  >
                    <Trash2 size={16} />
                    Clear History
                  </button>
                )}
              </div>

              <div className="bg-[#111] border border-white/10 rounded-xl p-6">
                <div className="flex justify-between items-center border-b border-white/10 pb-5">
                  <h3 className="font-semibold">All Analyses</h3>

                  <span className="text-xs text-neutral-500">
                    {total} records
                  </span>
                </div>

                {history.length === 0 ? (
                  <div className="text-center py-20">
                    <History
                      size={35}
                      className="mx-auto text-neutral-700 mb-5"
                    />

                    <p className="text-neutral-400 font-medium">
                      No analysis history
                    </p>

                    <p className="text-sm text-neutral-600 mt-2">
                      Your predictions will appear here.
                    </p>

                    <button
                      onClick={() => changePage("Sentiment Analyser")}
                      className="mt-6 bg-white text-black px-6 py-3 rounded-lg text-sm font-semibold hover:bg-neutral-200"
                    >
                      Start Analysing
                    </button>
                  </div>
                ) : (
                  history.map((item) => (
                    <HistoryItem
                      key={item.id}
                      item={item}
                      onOpen={openHistoryItem}
                    />
                  ))
                )}
              </div>
            </>
          )}

          {/* FOOTER */}
          <footer className="mt-12 border-t border-white/10 pt-6 flex flex-col sm:flex-row justify-between gap-3 text-xs text-neutral-600">
            <p>© 2026 Sentiment Analyser</p>
            <p>React · Transformers.js · DistilBERT</p>
          </footer>

        </section>
      </main>
    </div>
  );
}

export default App;

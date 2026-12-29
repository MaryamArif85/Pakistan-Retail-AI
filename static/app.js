(function () {
  "use strict";

  const EXAMPLES = [
    "Which product generated the highest revenue?",
    "Which product received the most defect complaints?",
    "What is the company's refund policy?",
    "Which products should management investigate first?",
    "Can a customer replace defective earbuds after five days?",
    "Analyze customer complaints and recommend improvements based on company policies.",
    "What is the shipping cost to Karachi?",
    "Do you offer installment payments?"
  ];

  // Theme toggle
  const themeToggle = document.getElementById("themeToggle");
  const themeIcon = document.getElementById("themeIcon");
  function syncThemeIcon() {
    const isDark = document.documentElement.getAttribute("data-theme") === "dark";
    themeIcon.textContent = isDark ? "☀" : "☾";
    themeToggle.setAttribute("aria-label", isDark ? "Switch to light mode" : "Switch to dark mode");
  }
  syncThemeIcon();
  themeToggle.addEventListener("click", () => {
    const next = document.documentElement.getAttribute("data-theme") === "dark" ? "light" : "dark";
    document.documentElement.setAttribute("data-theme", next);
    try { localStorage.setItem("retail-ai-theme", next); } catch (_) {}
    syncThemeIcon();
  });

  // Tabs (with keyboard navigation)
  const tabs = Array.from(document.querySelectorAll('[role="tab"]'));
  const panels = Array.from(document.querySelectorAll('[role="tabpanel"]'));
  let dashboardLoaded = false;
  let reviewsLoaded = false;

  function activateTab(name) {
    tabs.forEach((btn) => {
      const selected = btn.dataset.tab === name;
      btn.classList.toggle("active", selected);
      btn.setAttribute("aria-selected", selected ? "true" : "false");
      btn.tabIndex = selected ? 0 : -1;
    });
    panels.forEach((panel) => {
      const show = panel.id === "panel-" + name;
      panel.hidden = !show;
      panel.classList.toggle("active", show);
    });
    if (name === "dashboard" && !dashboardLoaded) loadDashboard();
    if (name === "reviews" && !reviewsLoaded) loadReviews(1);
  }

  tabs.forEach((btn, idx) => {
    btn.addEventListener("click", () => activateTab(btn.dataset.tab));
    btn.addEventListener("keydown", (ev) => {
      if (ev.key === "ArrowRight" || ev.key === "ArrowLeft") {
        ev.preventDefault();
        const nextIdx = ev.key === "ArrowRight" ? (idx + 1) % tabs.length : (idx - 1 + tabs.length) % tabs.length;
        tabs[nextIdx].focus();
        activateTab(tabs[nextIdx].dataset.tab);
      }
    });
  });

  // Helpers
  function el(tag, className, text) {
    const node = document.createElement(tag);
    if (className) node.className = className;
    if (text !== undefined && text !== null) node.textContent = String(text);
    return node;
  }

  function formatPKR(val) {
    return "PKR " + Math.round(Number(val || 0)).toLocaleString("en-US");
  }

  // Safe inline renderer: supports **bold** and [file#chunk] citations with zero innerHTML.
  function appendSafeInline(parent, text) {
    const re = /(\*\*[^*]+\*\*|\[[^\]#\s]+#\d+\])/g;
    let last = 0;
    let m;
    while ((m = re.exec(text)) !== null) {
      if (m.index > last) {
        parent.appendChild(document.createTextNode(text.slice(last, m.index)));
      }
      const token = m[0];
      if (token.startsWith("**") && token.endsWith("**")) {
        parent.appendChild(el("strong", "", token.slice(2, -2)));
      } else {
        parent.appendChild(el("span", "cite-pill", token));
      }
      last = re.lastIndex;
    }
    if (last < text.length) {
      parent.appendChild(document.createTextNode(text.slice(last)));
    }
  }

  function renderSafeBody(text) {
    const wrap = el("div", "msg-body");
    const lines = String(text || "").split(/\r?\n/);
    let listEl = null;
    let listType = null;

    function flushList() {
      if (listEl) {
        wrap.appendChild(listEl);
        listEl = null;
        listType = null;
      }
    }

    lines.forEach((raw, idx) => {
      let line = raw.trim();
      if (!line) {
        return;
      }
      if (/^\|.*\|$/.test(line)) {
        if (/^[|\s:\-]+$/.test(line)) return;
        const next = (lines[idx + 1] || "").trim();
        if (/^[|\s:\-]+$/.test(next)) return;
        const cells = line.slice(1, -1).split("|").map((c) => c.trim()).filter(Boolean);
        if (!cells.length) return;
        line = "- **" + cells[0] + "**: " + cells.slice(1).join(" \u00b7 ");
      }
      const bulletMatch = line.match(/^[-*•]\s+(.*)$/);
      const numMatch = line.match(/^(\d+)\.\s+(.*)$/);
      if (bulletMatch) {
        if (listType !== "ul") {
          flushList();
          listEl = document.createElement("ul");
          listType = "ul";
        }
        const li = document.createElement("li");
        appendSafeInline(li, bulletMatch[1]);
        listEl.appendChild(li);
      } else if (numMatch) {
        if (listType !== "ol") {
          flushList();
          listEl = document.createElement("ol");
          listEl.start = parseInt(numMatch[1], 10) || 1;
          listType = "ol";
        }
        const li = document.createElement("li");
        appendSafeInline(li, numMatch[2]);
        listEl.appendChild(li);
      } else {
        flushList();
        const p = document.createElement("p");
        appendSafeInline(p, line);
        wrap.appendChild(p);
      }
    });
    flushList();
    return wrap;
  }

  // Chat logic
  const exampleChips = document.getElementById("exampleChips");
  const chatThread = document.getElementById("chatThread");
  const chatEmpty = document.getElementById("chatEmpty");
  const clearChatBtn = document.getElementById("clearChatBtn");
  if (clearChatBtn) clearChatBtn.addEventListener("click", () => {
    if (isLoading) return;
    chatThread.replaceChildren(chatEmpty);
    chatEmpty.hidden = false;
    questionInput.focus();
  });
  const chatForm = document.getElementById("chatForm");
  const questionInput = document.getElementById("questionInput");
  const sendBtn = document.getElementById("sendBtn");
  const charCount = document.getElementById("charCount");
  const composerError = document.getElementById("composerError");
  const maxLen = parseInt(questionInput.getAttribute("maxlength"), 10) || 500;

  let isLoading = false;
  const chipButtons = [];

  EXAMPLES.forEach((q) => {
    const b = el("button", "chip", q);
    b.type = "button";
    b.addEventListener("click", () => {
      if (!isLoading) sendQuestion(q);
    });
    exampleChips.appendChild(b);
    chipButtons.push(b);
  });

  function setLoading(loading) {
    isLoading = loading;
    sendBtn.disabled = loading;
    questionInput.disabled = loading;
    chipButtons.forEach((b) => { b.disabled = loading; });
    sendBtn.textContent = loading ? "Sending…" : "Send";
  }

  questionInput.addEventListener("input", () => {
    charCount.textContent = questionInput.value.length + "/" + maxLen;
    composerError.hidden = true;
  });

  chatForm.addEventListener("submit", (ev) => {
    ev.preventDefault();
    if (isLoading) return;
    const text = questionInput.value.trim();
    if (!text) {
      composerError.textContent = "Please enter a question before sending.";
      composerError.hidden = false;
      return;
    }
    if (text.length > maxLen) {
      composerError.textContent = "Question must be " + maxLen + " characters or fewer.";
      composerError.hidden = false;
      return;
    }
    questionInput.value = "";
    charCount.textContent = "0/" + maxLen;
    composerError.hidden = true;
    sendQuestion(text);
  });

  function createTypingNode() {
    const card = el("div", "card msg-bot");
    card.appendChild(el("span", "badge badge-offline", "Thinking…"));
    const dots = el("div", "typing");
    dots.setAttribute("aria-label", "Generating answer");
    dots.append(el("span"), el("span"), el("span"));
    card.appendChild(dots);
    return card;
  }

  function renderBotMessage(data, originalQuestion, isRequestError) {
    const card = el("article", "card msg-bot");

    const top = el("div", "msg-top");
    const badges = el("div", "badge-group");
    if (isRequestError) {
      badges.appendChild(el("span", "badge badge-error", "Error"));
    } else if (data.mode === "ai") {
      badges.appendChild(el("span", "badge badge-ai", "AI answer"));
    } else {
      badges.appendChild(el("span", "badge badge-offline", data.fallback_reason ? "Fallback answer" : "Offline answer"));
    }
    if (data.cached) {
      badges.appendChild(el("span", "badge badge-cached", "Cached"));
    }
    top.appendChild(badges);

    const actions = el("div", "msg-actions");
    const copyBtn = el("button", "btn btn-secondary btn-sm", "Copy");
    copyBtn.type = "button";
    copyBtn.setAttribute("aria-label", "Copy answer");
    copyBtn.addEventListener("click", async () => {
      try {
        await navigator.clipboard.writeText(data.answer || "");
        copyBtn.textContent = "Copied!";
        setTimeout(() => { copyBtn.textContent = "Copy"; }, 1800);
      } catch (_) {
        copyBtn.textContent = "Select text";
        setTimeout(() => { copyBtn.textContent = "Copy"; }, 1800);
      }
    });
    actions.appendChild(copyBtn);

    if (isRequestError || data.fallback_reason) {
      const retryBtn = el("button", "btn btn-secondary btn-sm", "Retry");
      retryBtn.type = "button";
      retryBtn.addEventListener("click", () => {
        if (!isLoading) sendQuestion(originalQuestion);
      });
      actions.appendChild(retryBtn);
    }
    top.appendChild(actions);
    card.appendChild(top);

    if (data.fallback_reason) {
      card.appendChild(el("div", "fallback-note", data.fallback_reason));
    }

    card.appendChild(renderSafeBody(data.answer || "No response received."));

    if (!isRequestError) {
      const meta = el("div", "msg-meta");

      // Agent trace
      if (Array.isArray(data.trace) && data.trace.length) {
        const traceRow = el("div", "trace-row");
        traceRow.appendChild(el("span", "", "Agents: "));
        data.trace.forEach((step, i) => {
          if (i > 0) traceRow.appendChild(el("span", "", "→"));
          traceRow.appendChild(el("span", "trace-chip", step));
        });
        meta.appendChild(traceRow);
      }

      // Tokens used
      const tok = data.tokens || { prompt: 0, completion: 0, total: 0 };
      const calls = data.llm_calls || 0;
      const tokText = data.cached
        ? "Tokens used: 0 (served from disk cache)"
        : "Tokens used: " + tok.total + " (" + tok.prompt + " in / " + tok.completion + " out) · LLM calls: " + calls;
      meta.appendChild(el("div", "", tokText));

      // Expandable source citations
      if (Array.isArray(data.citations) && data.citations.length) {
        const details = el("details", "citations-details");
        const summary = el("summary", "", "Source citations (" + data.citations.length + ")");
        details.appendChild(summary);
        const list = el("div", "citation-list");
        data.citations.forEach((c) => {
          const item = el("div", "citation-item");
          const head = el("div", "citation-head");
          head.appendChild(el("span", "", "[" + c.id + "]"));
          if (typeof c.score === "number") {
            head.appendChild(el("span", "", "Similarity: " + c.score.toFixed(2)));
          }
          item.appendChild(head);
          item.appendChild(el("div", "", c.text || ""));
          list.appendChild(item);
        });
        details.appendChild(list);
        meta.appendChild(details);
      }

      card.appendChild(meta);
    }

    return card;
  }

  async function sendQuestion(text) {
    if (chatEmpty) chatEmpty.hidden = true;
    const userBubble = el("div", "msg-user", text);
    chatThread.appendChild(userBubble);
    const typingNode = createTypingNode();
    chatThread.appendChild(typingNode);
    typingNode.scrollIntoView({ behavior: "smooth", block: "end" });
    setLoading(true);

    try {
      const resp = await fetch("/ask", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ question: text })
      });
      const data = await resp.json().catch(() => ({}));
      typingNode.remove();
      if (!resp.ok) {
        chatThread.appendChild(
          renderBotMessage({ answer: data.error || "Request failed. Please try again." }, text, true)
        );
      } else {
        chatThread.appendChild(renderBotMessage(data, text, false));
      }
    } catch (_) {
      typingNode.remove();
      chatThread.appendChild(
        renderBotMessage({ answer: "Network error: could not reach the server. Please retry." }, text, true)
      );
    } finally {
      setLoading(false);
      chatThread.lastElementChild?.scrollIntoView({ behavior: "smooth", block: "end" });
      questionInput.focus();
    }
  }

  // Dashboard
  async function loadDashboard() {
    const errEl = document.getElementById("dashboardError");
    const loadingEl = document.getElementById("dashboardLoading");
    const contentEl = document.getElementById("dashboardContent");
    errEl.hidden = true;
    loadingEl.hidden = false;
    contentEl.hidden = true;

    try {
      const resp = await fetch("/api/dashboard");
      const data = await resp.json();
      if (!resp.ok) throw new Error(data.error || "Could not load dashboard.");

      const s = data.summary;
      const kpis = [
        { label: "Net Revenue (Completed)", value: formatPKR(s.net_revenue), sub: "After discounts · " + s.completed_orders.toLocaleString() + " orders" },
        { label: "Clean Orders", value: s.clean_orders.toLocaleString(), sub: s.duplicates_removed + " duplicates removed (from " + s.raw_orders.toLocaleString() + ")" },
        { label: "Top Product", value: s.top_product, sub: formatPKR(s.top_product_revenue) + " net revenue" },
        { label: "Most Defect Complaints", value: s.top_defect_product, sub: s.top_defect_count + " complaints · " + s.top_defect_rate + " / 100 orders" },
        { label: "Avg Order Value", value: formatPKR(s.avg_order_value), sub: "Return " + s.return_rate_pct + "% · Cancel " + s.cancel_rate_pct + "%" },
        { label: "Reviews & KB Chunks", value: s.total_reviews.toLocaleString() + " reviews", sub: s.kb_chunks + " policy chunks in " + (s.kb_backend === "tfidf" ? "TF-IDF index" : "ChromaDB") }
      ];

      const kpiGrid = document.getElementById("kpiGrid");
      kpiGrid.replaceChildren();
      kpis.forEach((k) => {
        const card = el("div", "card kpi-card");
        card.appendChild(el("div", "kpi-label", k.label));
        card.appendChild(el("div", "kpi-value", k.value));
        card.appendChild(el("div", "kpi-sub", k.sub));
        kpiGrid.appendChild(card);
      });

      const accNote = document.getElementById("accuracyNote");
      if (data.examples_accuracy) {
        accNote.textContent = "examples.csv accuracy: " + data.examples_accuracy.accuracy_pct + "% (" + data.examples_accuracy.mismatches + " mismatches)";
      } else {
        accNote.textContent = "data/examples.csv not present — accuracy unmeasured";
      }

      const bars = document.getElementById("categoryBars");
      bars.replaceChildren();
      const maxCount = Math.max(1, ...data.categories.map((c) => c.count));
      data.categories.forEach((c) => {
        const row = el("div", "cat-row");
        row.appendChild(el("span", "", c.category));
        const track = el("div", "cat-track");
        const fill = el("div", "cat-fill");
        fill.style.width = ((c.count / maxCount) * 100).toFixed(1) + "%";
        track.appendChild(fill);
        row.appendChild(track);
        row.appendChild(el("strong", "", String(c.count)));
        bars.appendChild(row);
      });

      const pBody = document.getElementById("priorityBody");
      pBody.replaceChildren();
      data.priorities.forEach((p, idx) => {
        const tr = document.createElement("tr");
        tr.appendChild(el("td", "", String(idx + 1)));
        tr.appendChild(el("td", "", p.product));
        tr.appendChild(el("td", "num", formatPKR(p.net_revenue)));
        tr.appendChild(el("td", "num", String(p.defects)));
        tr.appendChild(el("td", "num", p.defects_per_100.toFixed(1)));
        tr.appendChild(el("td", "num", p.return_rate_pct.toFixed(1) + "%"));
        tr.appendChild(el("td", "num", p.priority_score.toFixed(1)));
        pBody.appendChild(tr);
      });

      const chartsGrid = document.getElementById("chartsGrid");
      chartsGrid.replaceChildren();
      data.charts.forEach((ch) => {
        const btn = el("button", "chart-btn");
        btn.type = "button";
        const img = document.createElement("img");
        img.src = ch.url;
        img.alt = ch.title;
        img.loading = "lazy";
        btn.appendChild(img);
        btn.appendChild(el("div", "chart-caption", ch.title));
        btn.addEventListener("click", () => openChartModal(ch.title, ch.url));
        chartsGrid.appendChild(btn);
      });

      loadingEl.hidden = true;
      contentEl.hidden = false;
      dashboardLoaded = true;
    } catch (e) {
      loadingEl.hidden = true;
      errEl.textContent = e.message || "Failed to load dashboard.";
      errEl.hidden = false;
    }
  }

  // Chart Modal
  const chartModal = document.getElementById("chartModal");
  const chartModalTitle = document.getElementById("chartModalTitle");
  const chartModalImg = document.getElementById("chartModalImg");
  const closeModalBtn = document.getElementById("closeModalBtn");

  function openChartModal(title, url) {
    chartModalTitle.textContent = title;
    chartModalImg.src = url;
    chartModalImg.alt = title;
    chartModal.hidden = false;
    closeModalBtn.focus();
  }
  function closeChartModal() {
    chartModal.hidden = true;
    chartModalImg.src = "";
  }
  closeModalBtn.addEventListener("click", closeChartModal);
  chartModal.addEventListener("click", (ev) => {
    if (ev.target === chartModal) closeChartModal();
  });
  document.addEventListener("keydown", (ev) => {
    if (ev.key === "Escape" && !chartModal.hidden) closeChartModal();
  });

  // Reviews tab
  const filterCategory = document.getElementById("filterCategory");
  const filterProduct = document.getElementById("filterProduct");
  const filterSearch = document.getElementById("filterSearch");
  const resetFiltersBtn = document.getElementById("resetFiltersBtn");
  const downloadCsvBtn = document.getElementById("downloadCsvBtn");
  const reviewsSummary = document.getElementById("reviewsSummary");
  const reviewsError = document.getElementById("reviewsError");
  const reviewsEmpty = document.getElementById("reviewsEmpty");
  const reviewsTableWrap = document.getElementById("reviewsTableWrap");
  const reviewsBody = document.getElementById("reviewsBody");
  const reviewsCards = document.getElementById("reviewsCards");
  const reviewsPagination = document.getElementById("reviewsPagination");
  const prevPageBtn = document.getElementById("prevPageBtn");
  const nextPageBtn = document.getElementById("nextPageBtn");
  const pageIndicator = document.getElementById("pageIndicator");

  let reviewsPage = 1;
  let reviewsTotalPages = 1;
  let filterDropdownsFilled = false;
  let searchTimer = null;

  function buildReviewParams(page) {
    const p = new URLSearchParams();
    p.set("category", filterCategory.value || "All");
    p.set("product", filterProduct.value || "All");
    if (filterSearch.value.trim()) p.set("q", filterSearch.value.trim());
    if (page) p.set("page", String(page));
    return p;
  }

  function updateDownloadLink() {
    const p = new URLSearchParams();
    p.set("category", filterCategory.value || "All");
    p.set("product", filterProduct.value || "All");
    if (filterSearch.value.trim()) p.set("q", filterSearch.value.trim());
    downloadCsvBtn.href = "/api/reviews/download?" + p.toString();
  }

  async function loadReviews(page) {
    reviewsPage = page || 1;
    reviewsError.hidden = true;
    updateDownloadLink();

    try {
      const resp = await fetch("/api/reviews?" + buildReviewParams(reviewsPage).toString());
      const data = await resp.json();
      if (!resp.ok) throw new Error(data.error || "Could not load reviews.");

      if (!filterDropdownsFilled) {
        data.categories.forEach((c) => {
          const opt = document.createElement("option");
          opt.value = c;
          opt.textContent = c;
          filterCategory.appendChild(opt);
        });
        data.products.forEach((p) => {
          const opt = document.createElement("option");
          opt.value = p;
          opt.textContent = p;
          filterProduct.appendChild(opt);
        });
        filterDropdownsFilled = true;
      }

      reviewsTotalPages = data.total_pages;
      reviewsSummary.textContent = "Showing " + data.reviews.length + " on page " + data.page + " (" + data.total.toLocaleString() + " matching of " + data.total_all.toLocaleString() + " total reviews)";

      reviewsBody.replaceChildren();
      reviewsCards.replaceChildren();

      if (data.reviews.length === 0) {
        reviewsEmpty.hidden = false;
        reviewsTableWrap.hidden = true;
        reviewsPagination.hidden = true;
      } else {
        reviewsEmpty.hidden = true;
        reviewsTableWrap.hidden = false;
        reviewsPagination.hidden = false;

        data.reviews.forEach((r) => {
          const tr = document.createElement("tr");
          tr.appendChild(el("td", "", String(r.review_id)));
          tr.appendChild(el("td", "", r.product_name));
          tr.appendChild(el("td", "", r.city));
          const catTd = document.createElement("td");
          catTd.appendChild(el("span", "cat-pill", r.category));
          tr.appendChild(catTd);
          tr.appendChild(el("td", "", r.review_text));
          tr.appendChild(el("td", "", r.method));
          reviewsBody.appendChild(tr);

          const card = el("div", "review-card");
          const top = el("div", "review-card-top");
          top.appendChild(el("strong", "", r.product_name + " · " + r.city));
          top.appendChild(el("span", "cat-pill", r.category));
          card.appendChild(top);
          card.appendChild(el("p", "review-card-text", r.review_text));
          card.appendChild(el("div", "review-card-meta", "Review #" + r.review_id + " · Order #" + r.order_id + " · Method: " + r.method));
          reviewsCards.appendChild(card);
        });

        pageIndicator.textContent = "Page " + data.page + " of " + data.total_pages;
        prevPageBtn.disabled = data.page <= 1;
        nextPageBtn.disabled = data.page >= data.total_pages;
      }

      reviewsLoaded = true;
    } catch (e) {
      reviewsError.textContent = e.message || "Failed to load reviews.";
      reviewsError.hidden = false;
    }
  }

  filterCategory.addEventListener("change", () => loadReviews(1));
  filterProduct.addEventListener("change", () => loadReviews(1));
  filterSearch.addEventListener("input", () => {
    clearTimeout(searchTimer);
    searchTimer = setTimeout(() => loadReviews(1), 220);
  });
  resetFiltersBtn.addEventListener("click", () => {
    filterCategory.value = "All";
    filterProduct.value = "All";
    filterSearch.value = "";
    loadReviews(1);
  });
  prevPageBtn.addEventListener("click", () => {
    if (reviewsPage > 1) loadReviews(reviewsPage - 1);
  });
  nextPageBtn.addEventListener("click", () => {
    if (reviewsPage < reviewsTotalPages) loadReviews(reviewsPage + 1);
  });
})();

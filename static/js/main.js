"use strict";

document.addEventListener("DOMContentLoaded", () => {
  drawModel();
  drawSpaces();
  drawCouplings();
  chartCats();
  chartAligned();
  chartData();
  chartReal();
  const charts = { measure: chartMeasure(), gap: chartGap(), pairs: chartPairs(), sota: chartSota() };

  // light / dark: the toggle stores the reader's choice; without one, the page follows the system's setting
  const root = document.documentElement;
  const stored = () => { try { return localStorage.getItem("theme"); } catch (e) { return null; } };
  document.querySelectorAll(".theme-toggle").forEach(btn => {
    btn.addEventListener("click", () => {
      const next = root.getAttribute("data-theme") === "dark" ? "light" : "dark";
      root.setAttribute("data-theme", next);
      try { localStorage.setItem("theme", next); } catch (e) {}
    });
  });
  matchMedia("(prefers-color-scheme: dark)").addEventListener("change", e => {
    if (!stored()) root.setAttribute("data-theme", e.matches ? "dark" : "light");
  });

  // segmented toggles & benchmark KPI tablist
  const sotaCards = [...document.querySelectorAll(".number[data-sota]")];
  function selectSota(key) {
    charts.sota.update(key);
    const tg = document.getElementById("sota-toggle");
    if (tg) tg.querySelectorAll("button").forEach(x => x.classList.toggle("on", x.dataset.v === key));
    sotaCards.forEach(x => {
      const active = x.dataset.sota === key;
      x.classList.toggle("on", active);
      x.setAttribute("aria-selected", String(active));
    });
  }
  document.querySelectorAll(".toggle").forEach(tg => {
    tg.addEventListener("click", e => {
      const b = e.target.closest("button");
      if (!b) return;
      if (tg.dataset.for === "sota") { selectSota(b.dataset.v); return; }
      tg.querySelectorAll("button").forEach(x => x.classList.toggle("on", x === b));
      charts[tg.dataset.for].update(b.dataset.v);
    });
  });
  sotaCards.forEach((card, idx) => {
    card.addEventListener("click", () => selectSota(card.dataset.sota));
    card.addEventListener("keydown", e => {
      if (e.key !== "ArrowRight" && e.key !== "ArrowLeft") return;
      e.preventDefault();
      const nextIdx = (idx + (e.key === "ArrowRight" ? 1 : -1) + sotaCards.length) % sotaCards.length;
      sotaCards[nextIdx].focus();
      selectSota(sotaCards[nextIdx].dataset.sota);
    });
  });

  // FAQ accessible accordion (collapsed by default)
  document.querySelectorAll(".faq-q").forEach(btn => {
    btn.addEventListener("click", () => {
      const expanded = btn.getAttribute("aria-expanded") === "true";
      const panel = document.getElementById(btn.getAttribute("aria-controls"));
      btn.setAttribute("aria-expanded", String(!expanded));
      if (panel) panel.hidden = expanded;
    });
  });

  // reveal figures as they scroll into view
  const io = new IntersectionObserver(entries => entries.forEach(en => {
    if (en.isIntersecting) { en.target.classList.add("in"); io.unobserve(en.target); }
  }), { threshold: 0.12 });
  document.querySelectorAll(".reveal").forEach(n => io.observe(n));

  // highlight the active section in desktop & mobile contents + collapsible mobile TOC
  const desktopLinks = [...document.querySelectorAll(".toc a")];
  const mobileLinks = [...document.querySelectorAll(".mobile-toc-menu a")];
  const allTocLinks = [...desktopLinks, ...mobileLinks];
  const mobileBar = document.getElementById("mobile-bar");
  const mobileTocBtn = document.getElementById("mobile-toc-btn");
  const mobileTocMenu = document.getElementById("mobile-toc-menu");
  const mobileTocCur = document.getElementById("mobile-toc-cur");

  const setMobileTocOpen = open => {
    if (!mobileTocBtn || !mobileTocMenu) return;
    mobileTocBtn.setAttribute("aria-expanded", String(open));
    mobileTocMenu.hidden = !open;
  };
  if (mobileTocBtn && mobileTocMenu) {
    mobileTocBtn.addEventListener("click", () => {
      setMobileTocOpen(mobileTocMenu.hidden);
    });
    mobileLinks.forEach(a => a.addEventListener("click", () => setMobileTocOpen(false)));
    document.addEventListener("click", e => {
      if (!mobileTocMenu.hidden && mobileBar && !mobileBar.contains(e.target)) setMobileTocOpen(false);
    });
    document.addEventListener("keydown", e => {
      if (e.key === "Escape" && !mobileTocMenu.hidden) {
        setMobileTocOpen(false);
        mobileTocBtn.focus();
      }
    });
  }

  const targets = desktopLinks.map(a => document.querySelector(a.getAttribute("href"))).filter(Boolean);
  const labelById = new Map(desktopLinks.map(a => {
    const num = a.querySelector(".num")?.textContent || "";
    const txt = a.textContent.replace(num, "").trim();
    return [a.getAttribute("href").slice(1), num ? `${num} ${txt}` : txt];
  }));
  const spy = () => {
    const y = window.scrollY + window.innerHeight * 0.3;
    let cur = targets[0];
    targets.forEach(t => { if (t.offsetTop <= y) cur = t; });
    if (!cur) return;
    allTocLinks.forEach(a => a.classList.toggle("active", a.getAttribute("href") === "#" + cur.id));
    if (mobileTocCur && labelById.has(cur.id)) mobileTocCur.textContent = labelById.get(cur.id);
  };
  window.addEventListener("scroll", spy, { passive: true });
  spy();

  // teaser video: hide native controls until first click so the poster + centered Play button stay clean
  const teaserBox = document.getElementById("teaser");
  const teaserVideo = document.getElementById("teaser-video");
  const teaserPlay = document.getElementById("teaser-play");
  if (teaserBox && teaserVideo && teaserPlay) {
    const playLabel = teaserPlay.querySelector(".teaser-play-label");
    teaserVideo.controls = false;
    const startTeaser = () => {
      teaserVideo.controls = true;
      teaserVideo.muted = false;
      teaserBox.classList.add("is-playing");
      const p = teaserVideo.play();
      if (p && typeof p.catch === "function") {
        p.catch(() => {
          teaserVideo.muted = true;
          teaserVideo.play().catch(() => {});
        });
      }
    };
    teaserPlay.addEventListener("click", startTeaser);
    teaserVideo.addEventListener("play", () => {
      teaserVideo.controls = true;
      teaserBox.classList.add("is-playing");
    });
    teaserVideo.addEventListener("ended", () => {
      teaserBox.classList.remove("is-playing");
      if (playLabel) playLabel.textContent = "Replay overview";
    });
  }

  // one-click BibTeX copy
  const copyBtn = document.getElementById("copy-bib");
  const bibCode = document.getElementById("bib-code");
  if (copyBtn && bibCode) {
    let copyTimer = null;
    copyBtn.addEventListener("click", async () => {
      const txt = bibCode.textContent;
      try {
        await navigator.clipboard.writeText(txt);
      } catch (e) {
        const ta = document.createElement("textarea");
        ta.value = txt;
        ta.style.position = "fixed";
        ta.style.opacity = "0";
        document.body.appendChild(ta);
        ta.select();
        document.execCommand("copy");
        ta.remove();
      }
      copyBtn.textContent = "Copied ✓";
      copyBtn.classList.add("copied");
      clearTimeout(copyTimer);
      copyTimer = setTimeout(() => {
        copyBtn.textContent = "Copy";
        copyBtn.classList.remove("copied");
      }, 1600);
    });
  }
});

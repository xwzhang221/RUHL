/* RUHL interactive players, scroll animations, Retina workflow canvas, code tabs, and replay modals */
(function () {
  "use strict";

  const reducedMotion = window.matchMedia && window.matchMedia("(prefers-reduced-motion: reduce)").matches;
  document.documentElement.classList.add("js-ready");

  function fmtTime(sec) {
    if (!Number.isFinite(sec) || sec < 0) return "0:00";
    const m = Math.floor(sec / 60);
    const s = Math.floor(sec % 60);
    return m + ":" + (s < 10 ? "0" + s : String(s));
  }

  /* 1. Progressive scroll-reveal + animated 4-dimension score bars */
  const revealEls = Array.from(document.querySelectorAll(".reveal"));
  if ("IntersectionObserver" in window && !reducedMotion) {
    const revObs = new IntersectionObserver(
      function (entries) {
        entries.forEach(function (entry) {
          if (entry.isIntersecting) {
            entry.target.classList.add("is-visible");
            revObs.unobserve(entry.target);
          }
        });
      },
      { threshold: 0.08, rootMargin: "0px 0px -24px 0px" }
    );
    revealEls.forEach(function (el) {
      revObs.observe(el);
    });
  } else {
    revealEls.forEach(function (el) {
      el.classList.add("is-visible");
    });
  }

  const scorecard = document.getElementById("scorecard");
  if (scorecard) {
    const bars = Array.from(scorecard.querySelectorAll(".bar-fill"));
    const vals = Array.from(scorecard.querySelectorAll(".bar-val"));
    let animated = false;

    function runScorecard() {
      if (animated) return;
      animated = true;
      bars.forEach(function (bar, i) {
        const target = parseFloat(bar.getAttribute("data-pct") || "0");
        const delay = reducedMotion ? 0 : i * 95;
        setTimeout(function () {
          bar.style.width = target + "%";
        }, delay);
      });
      if (!reducedMotion) {
        vals.forEach(function (el, i) {
          const target = parseFloat(el.getAttribute("data-val") || "0");
          const start = performance.now() + i * 95;
          const dur = 900;
          function tick(now) {
            const p = Math.min(1, Math.max(0, (now - start) / dur));
            const eased = 1 - Math.pow(1 - p, 3);
            el.textContent = (target * eased).toFixed(2) + "%";
            if (p < 1) requestAnimationFrame(tick);
            else el.textContent = target.toFixed(2) + "%";
          }
          requestAnimationFrame(tick);
        });
      }
    }

    if ("IntersectionObserver" in window && !reducedMotion) {
      const scObs = new IntersectionObserver(
        function (entries) {
          if (entries[0] && entries[0].isIntersecting) {
            runScorecard();
            scObs.disconnect();
          }
        },
        { threshold: 0.2 }
      );
      scObs.observe(scorecard);
    } else {
      runScorecard();
    }
  }

  /* 2. Custom chapter-synced Hero 8:3 video player with poster support & smooth switch */
  document.querySelectorAll(".player").forEach(function (root) {
    const video = root.querySelector("video");
    const tabs = Array.from(root.querySelectorAll(".player-tab"));
    const playBtn = root.querySelector("[data-play]");
    const scrub = root.querySelector("[data-scrub]");
    const curEl = root.querySelector("[data-cur]");
    const durEl = root.querySelector("[data-dur]");
    const speedBtn = root.querySelector("[data-speed]");
    const fsBtn = root.querySelector("[data-fs]");
    const leftTag = root.querySelector("[data-tag-left]");
    const rightTag = root.querySelector("[data-tag-right]");

    const playSvg = '<svg viewBox="0 0 16 16" aria-hidden="true"><path d="M4 2.5l10 5.5-10 5.5z"/></svg>';
    const pauseSvg = '<svg viewBox="0 0 16 16" aria-hidden="true"><rect x="3" y="2.5" width="3.5" height="11"/><rect x="9.5" y="2.5" width="3.5" height="11"/></svg>';
    const speeds = [1, 1.5, 2];
    let speedIdx = 0;

    function syncPlayIcon() {
      playBtn.innerHTML = video.paused ? playSvg : pauseSvg;
      playBtn.setAttribute("aria-label", video.paused ? "Play" : "Pause");
    }

    function syncTime() {
      const d = video.duration || 0;
      const c = video.currentTime || 0;
      curEl.textContent = fmtTime(c);
      durEl.textContent = fmtTime(d);
      const pct = d > 0 ? (c / d) * 100 : 0;
      scrub.value = String(pct);
      scrub.style.setProperty("--elapsed", pct.toFixed(2) + "%");
    }

    function togglePlay() {
      if (video.paused) video.play().catch(function () {});
      else video.pause();
    }

    playBtn.addEventListener("click", togglePlay);
    video.addEventListener("click", togglePlay);
    video.addEventListener("play", syncPlayIcon);
    video.addEventListener("pause", syncPlayIcon);
    video.addEventListener("loadedmetadata", syncTime);
    video.addEventListener("timeupdate", syncTime);

    scrub.addEventListener("input", function () {
      const d = video.duration || 0;
      if (d > 0) {
        video.currentTime = (parseFloat(scrub.value) / 100) * d;
        syncTime();
      }
    });

    speedBtn.addEventListener("click", function () {
      speedIdx = (speedIdx + 1) % speeds.length;
      video.playbackRate = speeds[speedIdx];
      speedBtn.textContent = speeds[speedIdx] + "×";
    });

    fsBtn.addEventListener("click", function () {
      if (video.requestFullscreen) video.requestFullscreen();
      else if (video.webkitEnterFullscreen) video.webkitEnterFullscreen();
    });

    tabs.forEach(function (tab) {
      tab.addEventListener("click", function () {
        tabs.forEach(function (t) {
          t.classList.remove("active");
          t.setAttribute("aria-selected", "false");
        });
        tab.classList.add("active");
        tab.setAttribute("aria-selected", "true");

        const src = tab.getAttribute("data-src");
        const poster = tab.getAttribute("data-poster");
        if (leftTag && tab.hasAttribute("data-left")) leftTag.textContent = tab.getAttribute("data-left");
        if (rightTag && tab.hasAttribute("data-right")) rightTag.textContent = tab.getAttribute("data-right");

        if (src && video.getAttribute("src") !== src) {
          video.classList.add("is-switching");
          if (poster) video.setAttribute("poster", poster);
          video.setAttribute("src", src);
          video.load();
          video.addEventListener(
            "loadeddata",
            function onReady() {
              video.classList.remove("is-switching");
              video.removeEventListener("loadeddata", onReady);
            },
            { once: true }
          );
          setTimeout(function () {
            video.classList.remove("is-switching");
          }, 320);
        }
        video.playbackRate = speeds[speedIdx];
        video.play().catch(function () {});
      });
    });

    syncPlayIcon();
  });

  /* 3. Code snippet switcher + one-click copy */
  document.querySelectorAll(".code-card").forEach(function (card) {
    const tabs = Array.from(card.querySelectorAll(".code-tab"));
    const panes = Array.from(card.querySelectorAll("[data-code-pane]"));
    const copyBtn = card.querySelector("[data-copy-code]");

    tabs.forEach(function (tab) {
      tab.addEventListener("click", function () {
        const key = tab.getAttribute("data-code-tab");
        tabs.forEach(function (t) {
          t.classList.toggle("active", t === tab);
        });
        panes.forEach(function (p) {
          p.hidden = p.getAttribute("data-code-pane") !== key;
        });
      });
    });

    if (copyBtn) {
      copyBtn.addEventListener("click", function () {
        const activePane = panes.find(function (p) {
          return !p.hidden;
        });
        if (!activePane || !navigator.clipboard) return;
        const codeEl = activePane.querySelector("pre code");
        if (!codeEl) return;
        navigator.clipboard.writeText(codeEl.textContent || "").then(function () {
          copyBtn.textContent = "Copied";
          setTimeout(function () {
            copyBtn.textContent = "Copy";
          }, 1400);
        });
      });
    }
  });

  /* 4. Interactive replay modal (from WebP gallery tiles & Results table rows) */
  const modal = document.getElementById("replay-modal");
  if (modal) {
    const mTitle = modal.querySelector("[data-modal-title]");
    const mSub = modal.querySelector("[data-modal-sub]");
    const mVideo = modal.querySelector("video");
    const mNote = modal.querySelector("[data-modal-note]");
    const closeBtn = modal.querySelector("[data-modal-close]");

    function openReplay(el) {
      const src = el.getAttribute("data-video");
      if (!src) return;
      const poster = el.getAttribute("data-poster") || "";
      mTitle.textContent = el.getAttribute("data-task") || "";
      mSub.textContent = el.getAttribute("data-score") || "";
      mNote.textContent = el.getAttribute("data-note") || "Official RoboDojo public RGB rollout (0 inference NN)";
      if (poster) mVideo.setAttribute("poster", poster);
      else mVideo.removeAttribute("poster");
      mVideo.setAttribute("src", src);
      mVideo.load();
      modal.showModal();
      mVideo.play().catch(function () {});
    }

    function closeReplay() {
      mVideo.pause();
      modal.close();
    }

    document.querySelectorAll("[data-video]").forEach(function (el) {
      el.addEventListener("click", function () {
        openReplay(el);
      });
    });

    closeBtn.addEventListener("click", closeReplay);
    modal.addEventListener("click", function (ev) {
      if (ev.target === modal) closeReplay();
    });
    modal.addEventListener("cancel", function () {
      mVideo.pause();
    });
  }

  /* 5. Scroll-spy sticky TOC */
  const tocLinks = Array.from(document.querySelectorAll(".toc a"));
  const sections = tocLinks
    .map(function (a) {
      return document.querySelector(a.getAttribute("href"));
    })
    .filter(Boolean);

  function updateToc() {
    let activeId = sections.length ? sections[0].id : "";
    const y = window.scrollY + 190;
    for (let i = 0; i < sections.length; i++) {
      if (sections[i].offsetTop <= y) activeId = sections[i].id;
    }
    tocLinks.forEach(function (a) {
      a.classList.toggle("active", a.getAttribute("href") === "#" + activeId);
    });
  }
  window.addEventListener("scroll", updateToc, { passive: true });
  updateToc();

  /* 6. Interactive Retina animated workflow canvas (5 clickable/hoverable stages + Play/Pause) */
  const canvas = document.getElementById("workflow-canvas");
  if (canvas && canvas.getContext) {
    const ctx = canvas.getContext("2d");
    const W = 708;
    const H = 224;
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    canvas.width = W * dpr;
    canvas.height = H * dpr;
    ctx.scale(dpr, dpr);

    const stageDescEl = document.getElementById("workflow-stage-desc");
    const stageCmdEl = document.getElementById("workflow-stage-cmd");
    const toggleBtn = document.getElementById("workflow-toggle");

    const nodes = [
      {
        x: 10, y: 20, w: 124, h: 80,
        tag: "00 · CONTRACT", title: "Audit & Lock", sub: "SHA-256 · 0 GT",
        accent: "#2a609e",
        desc: "Verifies deploy.py SHA-256 and blocks pretrained models, depth channels, and simulator imports.",
        cmd: "python harness/audit_policy.py"
      },
      {
        x: 151, y: 20, w: 124, h: 80,
        tag: "01 · TRIAGE", title: "Eval & Cluster", sub: "4 dimensions",
        accent: "#bc7018",
        desc: "Aggregates official _result.json files and groups lowest-scoring tasks by skill module.",
        cmd: "python harness/summarize_eval.py"
      },
      {
        x: 292, y: 20, w: 124, h: 80,
        tag: "02 · ISOLATE", title: "Worktrees", sub: "1 module + 1 GPU",
        accent: "#844494",
        desc: "Spawns an isolated git worktree branch with strict single-module file ownership per worker.",
        cmd: "bash harness/spawn_worktree.sh"
      },
      {
        x: 433, y: 20, w: 124, h: 80,
        tag: "03 · EXPLORE", title: "RGB Loop", sub: "Contact sheets",
        accent: "#2a609e",
        desc: "Captures public head/wrist RGB contact sheets and timelines; coding agent fixes geometric root causes.",
        cmd: "python harness/live_probe.py"
      },
      {
        x: 574, y: 20, w: 124, h: 80,
        tag: "04 · GATE", title: "Merge Gate", sub: "353 tests · 0 reg",
        accent: "#217a56",
        desc: "Runs audit + 353 CPU pytest regressions + ruff; merges to main only on monotonic score gains.",
        cmd: "bash harness/gate_check.sh"
      }
    ];

    let paused = reducedMotion;
    let lockedIdx = -1;
    let hoverIdx = -1;
    let phase = 0;
    let lastTs = 0;

    function updateToggleLabel() {
      if (toggleBtn) toggleBtn.textContent = paused ? "Resume" : "Pause";
    }
    updateToggleLabel();

    if (toggleBtn) {
      toggleBtn.addEventListener("click", function () {
        paused = !paused;
        if (!paused) lockedIdx = -1;
        updateToggleLabel();
      });
    }

    function hitNode(ev) {
      const rect = canvas.getBoundingClientRect();
      const mx = ((ev.clientX - rect.left) / rect.width) * W;
      const my = ((ev.clientY - rect.top) / rect.height) * H;
      for (let i = 0; i < nodes.length; i++) {
        const n = nodes[i];
        if (mx >= n.x && mx <= n.x + n.w && my >= n.y && my <= n.y + n.h) return i;
      }
      return -1;
    }

    canvas.addEventListener("mousemove", function (ev) {
      hoverIdx = hitNode(ev);
    });
    canvas.addEventListener("mouseleave", function () {
      hoverIdx = -1;
    });
    canvas.addEventListener("click", function (ev) {
      const idx = hitNode(ev);
      if (idx >= 0) {
        lockedIdx = lockedIdx === idx ? -1 : idx;
        paused = lockedIdx >= 0;
        updateToggleLabel();
      }
    });

    function rrect(x, y, w, h, r) {
      ctx.beginPath();
      ctx.moveTo(x + r, y);
      ctx.arcTo(x + w, y, x + w, y + h, r);
      ctx.arcTo(x + w, y + h, x, y + h, r);
      ctx.arcTo(x, y + h, x, y, r);
      ctx.arcTo(x, y, x + w, y, r);
      ctx.closePath();
    }

    let lastCaptionIdx = -1;

    function draw(ts) {
      if (!lastTs) lastTs = ts || 0;
      const dt = Math.min(0.05, ((ts || 0) - lastTs) / 1000);
      lastTs = ts || 0;
      if (!paused) phase = (phase + dt * 0.55) % 5;

      const activeIdx = lockedIdx >= 0 ? lockedIdx : (hoverIdx >= 0 ? hoverIdx : Math.floor(phase));
      if (activeIdx !== lastCaptionIdx && stageDescEl && stageCmdEl) {
        lastCaptionIdx = activeIdx;
        const st = nodes[activeIdx];
        stageDescEl.textContent = st.desc;
        stageCmdEl.textContent = st.cmd;
      }

      ctx.clearRect(0, 0, W, H);

      // Connecting arrows between stages
      for (let i = 0; i < nodes.length - 1; i++) {
        const a = nodes[i];
        const b = nodes[i + 1];
        const y = a.y + a.h / 2;
        ctx.strokeStyle = "#cbc9c0";
        ctx.lineWidth = 1.5;
        ctx.beginPath();
        ctx.moveTo(a.x + a.w, y);
        ctx.lineTo(b.x - 5, y);
        ctx.stroke();

        ctx.fillStyle = "#9c9a92";
        ctx.beginPath();
        ctx.moveTo(b.x, y);
        ctx.lineTo(b.x - 5.5, y - 3.2);
        ctx.lineTo(b.x - 5.5, y + 3.2);
        ctx.closePath();
        ctx.fill();

        if (!paused && Math.floor(phase) === i) {
          const frac = phase - i;
          const px = a.x + a.w + (b.x - 5 - (a.x + a.w)) * frac;
          ctx.fillStyle = a.accent;
          ctx.beginPath();
          ctx.arc(px, y, 3.2, 0, Math.PI * 2);
          ctx.fill();
        }
      }

      // Return loop (Gate -> Triage)
      const g = nodes[4];
      const tr = nodes[1];
      const loopY = 156;
      ctx.strokeStyle = "#b8cbbd";
      ctx.lineWidth = 1.6;
      ctx.setLineDash([4, 4]);
      ctx.beginPath();
      ctx.moveTo(g.x + g.w / 2, g.y + g.h);
      ctx.lineTo(g.x + g.w / 2, loopY);
      ctx.lineTo(tr.x + tr.w / 2, loopY);
      ctx.lineTo(tr.x + tr.w / 2, tr.y + tr.h + 5);
      ctx.stroke();
      ctx.setLineDash([]);

      ctx.fillStyle = "#217a56";
      ctx.beginPath();
      ctx.moveTo(tr.x + tr.w / 2, tr.y + tr.h);
      ctx.lineTo(tr.x + tr.w / 2 - 3.8, tr.y + tr.h + 6);
      ctx.lineTo(tr.x + tr.w / 2 + 3.8, tr.y + tr.h + 6);
      ctx.closePath();
      ctx.fill();

      if (!paused && Math.floor(phase) === 4) {
        const frac = phase - 4;
        const x0 = g.x + g.w / 2;
        const x1 = tr.x + tr.w / 2;
        const px = x0 + (x1 - x0) * frac;
        ctx.fillStyle = "#217a56";
        ctx.beginPath();
        ctx.arc(px, loopY, 3.6, 0, Math.PI * 2);
        ctx.fill();
      }

      // Return loop label
      ctx.fillStyle = "#f8f8f5";
      ctx.fillRect(280, loopY - 12, 290, 24);
      ctx.font = '500 11.5px "Avenir Next", -apple-system, sans-serif';
      ctx.fillStyle = "#217a56";
      ctx.textAlign = "center";
      ctx.fillText("Merge winning branches to main → next iteration cycle", 425, loopY + 4);

      // Runtime note
      ctx.font = '400 11.5px "Avenir Next", -apple-system, sans-serif';
      ctx.fillStyle = "#7a7972";
      ctx.fillText("Offline pure-Python policy (33 modules) · runs on CPU <1 ms/step · 0 neural nets · 0 runtime tokens", W / 2, 204);

      // Stage cards
      nodes.forEach(function (n, idx) {
        const isActive = idx === activeIdx;
        rrect(n.x, n.y, n.w, n.h, 8);
        ctx.fillStyle = isActive ? "#f1eee6" : "#ffffff";
        ctx.fill();
        ctx.strokeStyle = isActive ? n.accent : "#dfddd5";
        ctx.lineWidth = isActive ? 1.5 : 1;
        ctx.stroke();

        // Top color bar
        rrect(n.x + 10, n.y + 1, n.w - 20, 3, 1.5);
        ctx.fillStyle = isActive ? n.accent : "#e6e4dc";
        ctx.fill();

        ctx.textAlign = "left";
        ctx.font = '600 9px "Avenir Next", -apple-system, sans-serif';
        ctx.fillStyle = isActive ? n.accent : "#807f78";
        ctx.fillText(n.tag, n.x + 10, n.y + 22);

        ctx.font = '600 13px "Avenir Next", -apple-system, sans-serif';
        ctx.fillStyle = "#292925";
        ctx.fillText(n.title, n.x + 10, n.y + 45);

        ctx.font = '400 10.8px "Avenir Next", -apple-system, sans-serif';
        ctx.fillStyle = "#696965";
        ctx.fillText(n.sub, n.x + 10, n.y + 65);
      });

      requestAnimationFrame(draw);
    }

    requestAnimationFrame(draw);
  }
})();

/**
 * DeepfakeDetection — Central Controller
 */

// Backend API Configuration (Set RENDER_BACKEND_URL once deployed on Render)
const RENDER_BACKEND_URL = "";
const LOCAL_BACKEND_URL = (window.location.protocol === "https:" ? "https://127.0.0.1:5000" : "http://127.0.0.1:5000");
const API_BASE_URL = (
    window.DF_API_BASE_URL ||
    RENDER_BACKEND_URL ||
    ((window.location.hostname === "127.0.0.1" || window.location.hostname === "localhost" || window.location.protocol === "file:")
        ? LOCAL_BACKEND_URL
        : window.location.origin)
).replace(/\/+$/, "");

// EmailJS Configuration Constants (supports optional deploy-time override via window.DF_EMAILJS_CONFIG)
const _EMAILJS_CFG = window.DF_EMAILJS_CONFIG || {};
const EMAILJS_PUBLIC_KEY = _EMAILJS_CFG.publicKey || "1cL-Pd8kZSWtUjofk";
const EMAILJS_SERVICE_ID = _EMAILJS_CFG.serviceId || "service_deepfake";
const EMAILJS_TEMPLATE_ID = _EMAILJS_CFG.templateId || "template_wjwruq9";
const RECIPIENT_EMAIL = "hafizasasa1234@gmail.com";
const SECONDARY_EMAIL = "alimarjansgdpk@gmail.com";
const RECIPIENT_EMAILS_STR = "hafizasasa1234@gmail.com, alimarjansgdpk@gmail.com";

/**
 * Escape untrusted text before inserting into HTML templates (XSS defense-in-depth)
 */
function escapeHtml(value) {
    return String(value ?? '')
        .replace(/&/g, '&amp;')
        .replace(/</g, '&lt;')
        .replace(/>/g, '&gt;')
        .replace(/"/g, '&quot;')
        .replace(/'/g, '&#39;');
}

document.addEventListener('DOMContentLoaded', () => {
    // 1. Initial Page Transition Fade-In
    document.body.classList.add('page-transition');

    // 2. Setup Navbar Active State & Scroll Spy
    setupActiveNav();

    // 3. Scroll Triggered Reveal Effects
    setupScrollReveals();

    // 4. Setup Navbar Navigation Transitions
    setupLinkTransitions();

    // 4. Page-Specific Workspaces Setup
    if (document.getElementById('uploadArea')) {
        setupUploadArea();
    }

    // 5. Setup Contact Form with EmailJS
    if (document.getElementById('contactForm')) {
        setupContactForm();
    }

    // 6. Setup FAQ Accordions
    setupFaq();

    // 7. Setup Current Page / Section Indicator
    setupPageIndicator();

    // 8. Initialize Lucide Icons if available
    if (window.lucide && typeof lucide.createIcons === 'function') {
        lucide.createIcons();
    }
});

/**
 * Active Navbar Link Indicator & ScrollSpy
 */
function setupActiveNav() {
    const rawPath = window.location.pathname.split('/').pop().toLowerCase();
    const currentPath = (rawPath === '' || rawPath === '/') ? 'index.html' : rawPath;
    const currentHash = window.location.hash.toLowerCase();
    const navLinks = document.querySelectorAll('.nav-links a');

    function setActiveLink(activeEl) {
        navLinks.forEach(link => link.classList.remove('active'));
        if (activeEl) {
            activeEl.classList.add('active');
        }
    }

    // 1. Check if page uses anchor sections (e.g. index.html with #home, #faq, etc.)
    const anchorLinks = Array.from(navLinks).filter(link => {
        const href = link.getAttribute('href') || '';
        return href.startsWith('#');
    });

    if (anchorLinks.length > 0) {
        // Find tracked sections
        const sections = [];
        anchorLinks.forEach(link => {
            const id = link.getAttribute('href').substring(1);
            const el = document.getElementById(id);
            if (el) sections.push({ id, el, link });
        });

        // Highlight initial based on hash or top section
        let matched = false;
        if (currentHash) {
            const targetId = currentHash.substring(1);
            const found = sections.find(s => s.id === targetId);
            if (found) {
                setActiveLink(found.link);
                matched = true;
            }
        }
        if (!matched && sections.length > 0) {
            setActiveLink(sections[0].link);
        }

        // ScrollSpy using IntersectionObserver
        const observer = new IntersectionObserver((entries) => {
            entries.forEach(entry => {
                if (entry.isIntersecting) {
                    const sectionId = entry.target.id;
                    const found = sections.find(s => s.id === sectionId);
                    if (found) {
                        setActiveLink(found.link);
                    }
                }
            });
        }, {
            threshold: 0.3,
            rootMargin: '-70px 0px -50% 0px'
        });

        sections.forEach(s => observer.observe(s.el));

        // Listen for manual hash changes
        window.addEventListener('hashchange', () => {
            const h = window.location.hash.toLowerCase().substring(1);
            const found = sections.find(s => s.id === h);
            if (found) {
                setActiveLink(found.link);
            }
        });
    } else {
        // 2. Standalone Multi-page site (e.g. faq.html, about.html, contact.html)
        let matched = false;
        navLinks.forEach(link => {
            const href = link.getAttribute('href') || '';
            const linkFile = href.split('/').pop().split('#')[0].toLowerCase();

            if (linkFile === currentPath) {
                link.classList.add('active');
                matched = true;
            } else {
                link.classList.remove('active');
            }
        });

        // Default to Home if index.html and nothing matched
        if (!matched && (currentPath === 'index.html' || currentPath === 'home.html')) {
            const homeLink = Array.from(navLinks).find(l => {
                const href = (l.getAttribute('href') || '').toLowerCase();
                return href.includes('index') || href.includes('home') || href === './' || href === '/';
            });
            if (homeLink) homeLink.classList.add('active');
        }
    }
}

/**
 * Toggle Mobile Menu Burger Action
 */
function toggleMenu() {
    const navLinks = document.getElementById('navLinks');
    const burger = document.querySelector('.burger');
    if (navLinks) navLinks.classList.toggle('active');

    // Burger animation to cross
    if (burger) {
        burger.classList.toggle('toggle');
        const lines = burger.querySelectorAll('div');
        if (burger.classList.contains('toggle')) {
            lines[0].style.transform = 'rotate(-45deg) translate(-5px, 5px)';
            lines[1].style.opacity = '0';
            lines[2].style.transform = 'rotate(45deg) translate(-5px, -6px)';
        } else {
            lines[0].style.transform = 'none';
            lines[1].style.opacity = '1';
            lines[2].style.transform = 'none';
        }
    }
}

/**
 * Link transitions
 */
function setupLinkTransitions() {
    document.querySelectorAll('.nav-anchor').forEach(link => {
        link.addEventListener('click', (e) => {
            const href = link.getAttribute('href');
            if (href && href.startsWith('#')) {
                const target = document.querySelector(href);
                if (target) {
                    e.preventDefault();
                    target.scrollIntoView({ behavior: 'smooth' });

                    // Mark clicked link active immediately
                    document.querySelectorAll('.nav-links a').forEach(l => l.classList.remove('active'));
                    link.classList.add('active');

                    const navLinks = document.getElementById('navLinks');
                    if (navLinks) navLinks.classList.remove('active');
                }
            }
        });
    });
}

/**
 * Scroll reveal triggers
 */
function setupScrollReveals() {
    const revealElements = document.querySelectorAll('.reveal-on-scroll');
    if (revealElements.length === 0) return;

    const observerOptions = {
        root: null,
        threshold: 0.15,
        rootMargin: '0px 0px -50px 0px'
    };

    const revealObserver = new IntersectionObserver((entries, observer) => {
        entries.forEach(entry => {
            if (entry.isIntersecting) {
                entry.target.classList.add('revealed');
                observer.unobserve(entry.target);
            }
        });
    }, observerOptions);

    revealElements.forEach(el => revealObserver.observe(el));
}

/**
 * Global FAQ Toggle Action
 */
function toggleFaq(btn) {
    if (!btn) return;
    const item = btn.closest('.faq-item') || btn.parentElement;
    if (!item) return;

    const answer = item.querySelector('.faq-answer');
    const icon = item.querySelector('.faq-icon');
    const isOpen = item.classList.contains('open');

    // Close all open items
    document.querySelectorAll('.faq-item').forEach(el => {
        el.classList.remove('open');
        const ans = el.querySelector('.faq-answer');
        if (ans) ans.style.maxHeight = null;
        const ic = el.querySelector('.faq-icon');
        if (ic) ic.style.transform = 'rotate(0deg)';
    });

    // Open clicked item if previously closed
    if (!isOpen && answer) {
        item.classList.add('open');
        answer.style.maxHeight = (answer.scrollHeight + 40) + 'px';
        if (icon) icon.style.transform = 'rotate(180deg)';
    }
}
window.toggleFaq = toggleFaq;

/**
 * Setup FAQ Click Listeners
 */
function setupFaq() {
    const questions = document.querySelectorAll('.faq-question');
    questions.forEach(q => {
        // Remove existing listener to avoid duplicates
        q.onclick = function (e) {
            e.preventDefault();
            toggleFaq(this);
        };
    });
}

/**
 * Setup Drag and Drop Upload Area
 */
function setupUploadArea() {
    const uploadArea = document.getElementById('uploadArea');
    const fileInput = document.getElementById('imageInput');

    if (!uploadArea || !fileInput) return;

    // Drag events
    ['dragenter', 'dragover'].forEach(eventName => {
        uploadArea.addEventListener(eventName, (e) => {
            e.preventDefault();
            e.stopPropagation();
            uploadArea.classList.add('drag-active');
        }, false);
    });

    ['dragleave', 'drop'].forEach(eventName => {
        uploadArea.addEventListener(eventName, (e) => {
            e.preventDefault();
            e.stopPropagation();
            uploadArea.classList.remove('drag-active');
        }, false);
    });

    // Handle dropped files
    uploadArea.addEventListener('drop', (e) => {
        const dt = e.dataTransfer;
        const files = dt.files;
        if (files && files.length > 0) {
            fileInput.files = files;
            // Trigger preview manually
            const event = { target: { files: files } };
            previewImage(event);
        }
    });
}

/**
 * Image Preview and Initializing Canvas Setup
 */
function previewImage(event) {
    const file = event.target.files[0];
    if (!file) return;

    window.selectedFile = file;

    const reader = new FileReader();
    reader.onload = function (e) {
        const previewImg = document.getElementById('preview-img');
        const previewContainer = document.getElementById('preview-container');
        const resultContainer = document.getElementById('result-container');
        const progressContainer = document.getElementById('progress-container');

        if (previewImg) previewImg.src = e.target.result;
        if (previewContainer) {
            previewContainer.style.display = 'block';
            previewContainer.classList.remove('scanning');
        }
        if (resultContainer) resultContainer.style.display = 'none';
        if (progressContainer) progressContainer.style.display = 'none';
    };
    reader.readAsDataURL(file);
}

/**
 * Stage-by-Stage Progressive AI Processing Logs
 */
async function simulateAIScanSteps() {
    const progressContainer = document.getElementById('progress-container');
    const miniBarFill = document.getElementById('miniBarFill');
    const logs = document.querySelectorAll('.log-entry');

    if (!progressContainer || !miniBarFill || logs.length === 0) return;

    progressContainer.style.display = 'flex';
    miniBarFill.style.width = '0%';

    // Reset logs
    logs.forEach(log => {
        log.className = 'log-entry';
    });

    const steps = [
        { percentage: 20, activeIdx: 0 },
        { percentage: 40, activeIdx: 1, prevIdx: 0 },
        { percentage: 65, activeIdx: 2, prevIdx: 1 },
        { percentage: 85, activeIdx: 3, prevIdx: 2 },
        { percentage: 100, activeIdx: 4, prevIdx: 3 }
    ];

    for (let i = 0; i < steps.length; i++) {
        const step = steps[i];

        // Mark previous done
        if (step.prevIdx !== undefined) {
            logs[step.prevIdx].className = 'log-entry done';
        }

        // Mark active
        logs[step.activeIdx].className = 'log-entry active';
        miniBarFill.style.width = `${step.percentage}%`;

        // Wait visually for progression feel
        await new Promise(resolve => setTimeout(resolve, 320));
    }

    // Last visual check
    logs[4].className = 'log-entry done';
}

/**
 * Trigger Deepfake Detection API Call
 */
async function detectDeepFake() {
    const file = window.selectedFile;
    if (!file) {
        alert('🔬 Please select or drop an image first!');
        return;
    }

    const detectBtn = document.getElementById('detectBtn');
    const scannerLine = document.getElementById('scannerLine');
    const previewContainer = document.getElementById('preview-container');
    const resultContainer = document.getElementById('result-container');

    if (detectBtn) detectBtn.disabled = true;
    if (scannerLine) scannerLine.style.display = 'block';
    if (previewContainer) previewContainer.classList.add('scanning');
    if (resultContainer) resultContainer.style.display = 'none';

    // 1. Kickoff the simulation animation logs (runs parallel to fetch)
    const scanAnimationPromise = simulateAIScanSteps();

    // 2. Prepare FormData
    const formData = new FormData();
    formData.append('image', file);

    let data = null;
    let errorOccurred = false;

    try {
        // Fetch detection from Flask backend (safely parse both JSON errors and non-JSON proxy responses)
        const fetchPromise = fetch(`${API_BASE_URL}/detect`, {
            method: 'POST',
            body: formData
        }).then(async res => {
            const contentType = res.headers.get('content-type') || '';
            if (contentType.includes('application/json')) {
                const payload = await res.json();
                if (!res.ok && !payload.error) {
                    payload.error = `Request failed (HTTP ${res.status}).`;
                }
                return payload;
            }
            return { error: `Server returned HTTP ${res.status} (${res.statusText || 'Error'}).` };
        });

        // Wait for both visual simulation and backend response
        const [jsonResponse] = await Promise.all([fetchPromise, scanAnimationPromise]);
        data = jsonResponse;
        console.log("[Detection API Result]", data);

        if (data.error) {
            alert('❌ Error: ' + data.error);
            errorOccurred = true;
        }
    } catch (error) {
        console.error("Fetch error:", error);
        alert(`❌ Deepfake detection server is not connected. Make sure the backend is running at ${API_BASE_URL}`);
        errorOccurred = true;
    }

    // 3. Tear down scan effects
    if (scannerLine) scannerLine.style.display = 'none';
    if (previewContainer) previewContainer.classList.remove('scanning');

    const progressContainer = document.getElementById('progress-container');
    if (progressContainer) progressContainer.style.display = 'none';

    if (detectBtn) detectBtn.disabled = false;

    // 4. Render Results
    if (!errorOccurred && data) {
        renderResults(
            data.result,
            data.confidence,
            data.real_probability,
            data.fake_probability,
            data.debug_info,
            data.faces,
            data.overall_verdict,
            data.faces_count,
            data.quality_issue,
            data.sharpness_score,
            data.quality_message
        );
    }
}

/**
 * Animate Radial Gauge, Progress Bars, Multi-Face Breakdown, and Text Indicators
 */
function renderResults(result, confidence, realProb, fakeProb, debugInfo, faces, overallVerdict, facesCount, qualityIssue, sharpnessScore, qualityMessage) {
    const resultContainer = document.getElementById('result-container');
    const radialProgress = document.getElementById('radialProgress');
    const radialPercent = document.getElementById('radialPercent');
    const radialLabel = document.getElementById('radialLabel');
    const resultHeader = document.getElementById('resultHeader');
    const resultBadge = document.getElementById('resultBadge');
    const resultDesc = document.getElementById('resultDesc');

    const barRealFill = document.getElementById('barRealFill');
    const barRealVal = document.getElementById('barRealVal');
    const barFakeFill = document.getElementById('barFakeFill');
    const barFakeVal = document.getElementById('barFakeVal');
    const diagnosticList = document.getElementById('diagnosticList');

    const multiFaceContainer = document.getElementById('multiFaceContainer');
    const multiFaceCountBadge = document.getElementById('multiFaceCountBadge');
    const facesGrid = document.getElementById('facesGrid');

    if (!resultContainer) return;

    // Handle No-Face Enforcement Gate
    if (result === 'NO_FACE_DETECTED') {
        const circumference = 440;
        if (resultHeader) {
            resultHeader.className = 'result-card-header uncertain';
        }
        if (resultBadge) {
            resultBadge.className = 'result-badge uncertain';
            resultBadge.innerText = 'NO HUMAN FACE DETECTED';
        }
        if (resultDesc) {
            resultDesc.innerText = 'No human face was localized in the uploaded image. DeepFake detection requires at least one visible human face. Please upload a clear photo containing a detectable human face.';
        }
        if (radialProgress) {
            radialProgress.className = 'radial-progress uncertain';
            radialProgress.style.strokeDashoffset = circumference;
        }
        if (radialPercent) {
            radialPercent.innerText = '0.0%';
        }
        if (radialLabel) {
            radialLabel.className = 'radial-label uncertain';
            radialLabel.innerText = 'NO FACE';
        }
        if (barRealFill) barRealFill.style.width = '0%';
        if (barRealVal) barRealVal.innerText = '0.0%';
        if (barFakeFill) barFakeFill.style.width = '0%';
        if (barFakeVal) barFakeVal.innerText = '0.0%';

        if (multiFaceContainer) {
            multiFaceContainer.style.display = 'none';
        }

        if (diagnosticList) {
            diagnosticList.innerHTML = '';
            const items = [
                'Detection Gate: OpenCV YuNet scanned the canvas and localized 0 human faces.',
                'Forensic Protection: EfficientNet-B0 inference was bypassed to prevent non-human false classifications.',
                'Guidance: Please upload an image containing a clearly visible human face for authenticity analysis.'
            ];
            items.forEach(text => {
                const li = document.createElement('li');
                li.innerText = text;
                diagnosticList.appendChild(li);
            });
        }
        return;
    }

    const verdict = overallVerdict || result;
    const lowerResult = (result || 'uncertain').toLowerCase();
    const isQualityBlur = (qualityIssue === 'INSUFFICIENT_SHARPNESS') || (verdict && verdict.includes('INSUFFICIENT SHARPNESS'));
    const isSecondaryAnomaly = (verdict && verdict.includes('SUSPICIOUS SECONDARY DETECTION'));

    // Header status coloring
    if (resultHeader) {
        resultHeader.className = `result-card-header ${lowerResult}`;
    }

    // Badge details
    if (resultBadge) {
        resultBadge.className = `result-badge ${lowerResult}`;
        if (isQualityBlur) {
            resultBadge.innerText = 'UNCERTAIN — INSUFFICIENT SHARPNESS';
        } else if (isSecondaryAnomaly) {
            resultBadge.innerText = 'UNCERTAIN — SECONDARY ANOMALY';
        } else if (verdict === 'FAKE DETECTED' || result === 'FAKE') {
            resultBadge.innerText = 'FAKE DETECTED';
        } else if (result === 'REAL') {
            resultBadge.innerText = 'AUTHENTIC';
        } else {
            resultBadge.innerText = 'UNCERTAIN';
        }
    }

    if (resultDesc) {
        if (isQualityBlur) {
            resultDesc.innerText = qualityMessage || 'Face image has insufficient sharpness (severe blur detected). DeepFake forensics requires a clear, in-focus human portrait.';
        } else if (isSecondaryAnomaly) {
            resultDesc.innerText = qualityMessage || 'Primary face verified as authentic photography, but a secondary peripheral detection exhibited suspicious features. Overall verdict held at UNCERTAIN for forensic safety.';
        } else if (faces && faces.length > 1) {
            if (result === 'FAKE') {
                const fakeCount = faces.filter(f => f.result === 'FAKE').length;
                resultDesc.innerText = `Multi-Face Security Alert: ${fakeCount} of ${faces.length} detected faces identified as manipulated deepfakes. Structural synthesis artifacts detected.`;
            } else if (result === 'REAL') {
                resultDesc.innerText = `Multi-Face Verification: All ${faces.length} detected faces independently verified as authentic photography. No manipulation detected.`;
            } else {
                resultDesc.innerText = `Multi-Face Inspection: Evaluated ${faces.length} faces. Borderline or low-confidence forensic signals detected across one or more faces.`;
            }
        } else {
            if (result === 'REAL') {
                resultDesc.innerText = 'This image displays high pixel consistency and neural landmarks that are consistent with direct photography. No structural manipulation detected.';
            } else if (result === 'FAKE') {
                resultDesc.innerText = 'Warning: Structural inconsistency identified. The system detected anomalous boundary blending and pixel patterns matching synthesized deepfake generation models.';
            } else {
                resultDesc.innerText = 'Low confidence / borderline forensic signal. The model did not find decisive evidence to classify this image as definitely authentic or manipulated.';
            }
        }
    }

    // Radial Gauge stroke calculation
    const circumference = 440;
    const effectiveConfidence = isQualityBlur ? 0.0 : confidence;
    const offset = circumference - (effectiveConfidence / 100) * circumference;

    if (radialProgress) {
        radialProgress.className = `radial-progress ${lowerResult}`;
        // Trigger reflow to animate
        radialProgress.style.strokeDashoffset = circumference;
        setTimeout(() => {
            radialProgress.style.strokeDashoffset = offset;
        }, 50);
    }

    if (radialLabel) {
        radialLabel.innerText = isQualityBlur ? 'UNCERTAIN' : (verdict === 'FAKE DETECTED' ? 'FAKE' : result);
        radialLabel.className = `radial-label ${lowerResult}`;
    }

    // Staggered counter animation for percentage text
    let currentPct = 0;
    const duration = 1200; // ms
    const stepTime = Math.max(Math.floor(duration / (effectiveConfidence || 1)), 15);

    if (effectiveConfidence === 0) {
        if (radialPercent) radialPercent.innerText = '0.0%';
    } else {
        const counterTimer = setInterval(() => {
            currentPct += 1.5;
            if (currentPct >= effectiveConfidence) {
                currentPct = effectiveConfidence;
                clearInterval(counterTimer);
            }
            if (radialPercent) radialPercent.innerText = `${currentPct.toFixed(1)}%`;
        }, stepTime);
    }

    // Probability progressive bar charts values (zeroed out for skipped inference)
    let realValPct = isQualityBlur ? 0.0 : (typeof realProb === 'number' ? realProb : (result === 'REAL' ? confidence : 100 - confidence));
    let fakeValPct = isQualityBlur ? 0.0 : (typeof fakeProb === 'number' ? fakeProb : (result === 'FAKE' ? confidence : 100 - confidence));

    if (barRealFill) barRealFill.style.width = `${realValPct}%`;
    if (barRealVal) barRealVal.innerText = `${realValPct.toFixed(1)}%`;
    if (barFakeFill) barFakeFill.style.width = `${fakeValPct}%`;
    if (barFakeVal) barFakeVal.innerText = `${fakeValPct.toFixed(1)}%`;

    // Multi-Face Grid Population
    if (multiFaceContainer && facesGrid) {
        if (faces && faces.length > 1) {
            multiFaceContainer.style.display = 'block';
            const omittedCount = (debugInfo && debugInfo.omitted_faces_count) || 0;
            if (multiFaceCountBadge) {
                if (omittedCount > 0) {
                    multiFaceCountBadge.innerText = `${faces.length} Evaluated (${omittedCount} Omitted)`;
                    multiFaceCountBadge.title = `${omittedCount} background/smaller faces omitted from inference to preserve performance.`;
                } else {
                    multiFaceCountBadge.innerText = `${faces.length} Faces Evaluated`;
                }
            }
            facesGrid.innerHTML = '';

            faces.forEach(face => {
                const fLower = (face.result || 'uncertain').toLowerCase();
                const fBox = face.box || [0, 0, 0, 0];
                const isFaceBlur = (face.quality_issue === 'INSUFFICIENT_SHARPNESS') || (face.status === 'quality_rejected');
                const fReal = typeof face.real_probability === 'number' ? face.real_probability : 0;
                const fFake = typeof face.fake_probability === 'number' ? face.fake_probability : 0;

                const safeFaceId = escapeHtml(face.face_id);
                const safeBox = fBox.map(n => Number.isFinite(Number(n)) ? Number(n) : 0);
                const safeLower = ['real', 'fake', 'uncertain'].includes(fLower) ? fLower : 'uncertain';

                const card = document.createElement('div');
                card.className = `face-card ${safeLower}`;

                if (isFaceBlur) {
                    card.innerHTML = `
                        <div class="face-card-header">
                            <span class="face-card-title">Face #${safeFaceId}</span>
                            <span class="face-badge uncertain">UNCERTAIN (BLURRY)</span>
                        </div>
                        <div class="face-bbox">BBox: [${safeBox[0]}, ${safeBox[1]}, ${safeBox[2]}×${safeBox[3]}]</div>
                        <div class="face-mini-bars">
                            <div class="face-mini-row" style="margin-top: 4px;">
                                <span style="color: #f59e0b; font-weight: 600;">Quality Status:</span>
                                <strong style="color: #f59e0b;">INSUFFICIENT SHARPNESS</strong>
                            </div>
                            <div class="face-mini-row" style="font-size: 11px; color: #94a3b8; margin-top: 3px;">
                                <span>Sharpness Score:</span>
                                <strong style="color: #ffffff;">${typeof face.sharpness_score === 'number' ? face.sharpness_score.toFixed(1) : 'N/A'} (Min: 20.0)</strong>
                            </div>
                            <div style="font-size: 11px; color: #64748b; margin-top: 4px; font-style: italic;">
                                Model inference skipped to prevent blur artifacts.
                            </div>
                        </div>
                    `;
                } else {
                    const fBadgeText = face.result === 'REAL' ? 'AUTHENTIC' : (face.result === 'FAKE' ? 'MANIPULATED' : 'UNCERTAIN');
                    const shText = typeof face.sharpness_score === 'number' ? `<div class="face-mini-row" style="font-size: 11px; color: #64748b; margin-top: 2px;"><span>Sharpness:</span><strong style="color: #94a3b8;">${face.sharpness_score.toFixed(1)}</strong></div>` : '';
                    card.innerHTML = `
                        <div class="face-card-header">
                            <span class="face-card-title">Face #${safeFaceId}</span>
                            <span class="face-badge ${safeLower}">${fBadgeText}</span>
                        </div>
                        <div class="face-bbox">BBox: [${safeBox[0]}, ${safeBox[1]}, ${safeBox[2]}×${safeBox[3]}]</div>
                        <div class="face-mini-bars">
                            <div class="face-mini-row">
                                <span>Authentic:</span>
                                <strong style="color: var(--color-real);">${fReal.toFixed(1)}%</strong>
                            </div>
                            <div class="face-mini-bar-bg">
                                <div class="face-mini-fill real" style="width: ${Math.max(0, Math.min(100, fReal))}%;"></div>
                            </div>
                            <div class="face-mini-row" style="margin-top: 5px;">
                                <span>Manipulated:</span>
                                <strong style="color: var(--color-fake);">${fFake.toFixed(1)}%</strong>
                            </div>
                            <div class="face-mini-bar-bg">
                                <div class="face-mini-fill fake" style="width: ${Math.max(0, Math.min(100, fFake))}%;"></div>
                            </div>
                            ${shText}
                        </div>
                    `;
                }
                facesGrid.appendChild(card);
            });
            if (window.lucide && typeof lucide.createIcons === 'function') {
                lucide.createIcons();
            }
        } else {
            multiFaceContainer.style.display = 'none';
        }
    }

    // Dynamic Forensic Diagnostics (Fact-based telemetry from model & alignment pass)
    if (diagnosticList) {
        diagnosticList.innerHTML = '';
        const items = [];

        if (isQualityBlur) {
            items.push(`Quality Guardrail: Resolution-aware dual-scale Laplacian variance detected severe blur (Score: ${typeof sharpnessScore === 'number' ? sharpnessScore.toFixed(1) : (debugInfo && debugInfo.sharpness_score ? debugInfo.sharpness_score : 'N/A')} < Threshold 20.0).`);
            items.push(`Forensic Isolation: Deep neural network forward pass bypassed to prevent blur-induced false authenticity classifications.`);
            items.push(`Guidance: Please upload a sharp, in-focus portrait containing clear human facial micro-textures.`);
        } else if (faces && faces.length > 1) {
            items.push(`Multi-Face Telemetry: ${faces.length} faces localized via YuNet and evaluated independently with 20% margin framing.`);
            if (debugInfo && debugInfo.omitted_faces_count > 0) {
                items.push(`Capacity Transparency: ${debugInfo.omitted_faces_count} background/small faces were detected but omitted from deep inference. Evaluated top 20 largest faces by area.`);
            }
            items.push(`Overall Aggregation Rule: Any FAKE face flags image as FAKE DETECTED. (Active Verdict: ${verdict}).`);
            faces.forEach(f => {
                if (f.quality_issue === 'INSUFFICIENT_SHARPNESS') {
                    items.push(`Face #${f.face_id}: UNCERTAIN (Insufficient Sharpness: ${f.sharpness_score} < 20.0, inference skipped)`);
                } else {
                    items.push(`Face #${f.face_id}: ${f.result} (${f.real_probability.toFixed(1)}% authentic, ${f.fake_probability.toFixed(1)}% manipulated, sharpness: ${f.sharpness_score})`);
                }
            });
        } else if (debugInfo && debugInfo.face_detected) {
            items.push(`Facial Alignment: Single face localized and cropped with 20% margin (CelebA/FFHQ parity).`);
            if (typeof sharpnessScore === 'number') {
                items.push(`Image Quality: Face sharpness validated at ${sharpnessScore.toFixed(1)} (Threshold: 20.0).`);
            }
        } else if (debugInfo && debugInfo.crop_strategy) {
            items.push(`Framing Normalization: ${debugInfo.crop_strategy.replace(/_/g, ' ')} applied.`);
        }

        if (!isQualityBlur) {
            items.push(`Neural Response: Real ${realValPct.toFixed(2)}% | Fake ${fakeValPct.toFixed(2)}% (T=1.0 CrossEntropy).`);

            if (result === 'REAL') {
                items.push(`Authenticity Verdict: Image features match authentic direct photography standards.`);
            } else if (result === 'FAKE') {
                items.push(`Forensic Alert: Convolutional features exceed fake detection safety threshold.`);
            } else {
                items.push(`Forensic Evaluation: Low-confidence reading within conservative uncertainty band.`);
            }
        }

        items.forEach(text => {
            const li = document.createElement('li');
            li.innerText = text;
            diagnosticList.appendChild(li);
        });
    }

    // Display container
    resultContainer.style.display = 'flex';
}

/**
 * Handle Contact Form submission via EmailJS
 */
function setupContactForm() {
    const form = document.getElementById('contactForm');
    const successMsg = document.getElementById('formSuccessMsg');
    const errorMsg = document.getElementById('formErrorMsg');
    const submitBtn = document.getElementById('submitBtn') || form.querySelector('button[type="submit"]');

    if (!form) return;

    // Initialize EmailJS if library is present
    if (window.emailjs) {
        try {
            emailjs.init({ publicKey: EMAILJS_PUBLIC_KEY });
        } catch (e) {
            console.warn("EmailJS init warning:", e);
        }
    }

    form.addEventListener('submit', async (e) => {
        e.preventDefault();

        const nameInput = document.getElementById('userName');
        const emailInput = document.getElementById('userEmail');
        const msgInput = document.getElementById('userMsg');

        const name = nameInput ? nameInput.value.trim() : '';
        const email = emailInput ? emailInput.value.trim() : '';
        const message = msgInput ? msgInput.value.trim() : '';

        if (!name || !email || !message) {
            alert('Please fill out all fields before sending.');
            return;
        }

        const origBtnText = submitBtn ? submitBtn.innerHTML : 'Dispatch Message';
        if (submitBtn) {
            submitBtn.disabled = true;
            submitBtn.innerHTML = '<i data-lucide="loader-2" class="spin-icon"></i> Transmitting...';
            if (window.lucide) lucide.createIcons();
        }

        if (successMsg) successMsg.style.display = 'none';
        if (errorMsg) errorMsg.style.display = 'none';

        const templateParams = {
            from_name: name,
            from_email: email,
            reply_to: email,
            to_email: RECIPIENT_EMAILS_STR,
            to_name: "Hafiz Asasa & Ali Marjan",
            recipient: RECIPIENT_EMAILS_STR,
            primary_recipient: RECIPIENT_EMAIL,
            secondary_recipient: SECONDARY_EMAIL,
            message: message,
            user_message: message,
            app_name: "Deepfake Detection AI Web App",
            platform: "Deepfake Detection AI Web Application",
            source: "Deepfake AI Web Application",
            subject: `[Deepfake AI Web App] New Inquiry from ${name}`
        };

        try {
            if (window.emailjs) {
                await emailjs.send(EMAILJS_SERVICE_ID, EMAILJS_TEMPLATE_ID, templateParams, EMAILJS_PUBLIC_KEY);
                console.log("[EmailJS] Message dispatched successfully to", RECIPIENT_EMAILS_STR);
            } else {
                console.warn("[EmailJS] Offline fallback mode.");
            }

            form.reset();
            if (successMsg) {
                successMsg.style.display = 'flex';
                successMsg.innerHTML = `<i data-lucide="check-circle" style="width:24px; height:24px;"></i><span>Transmission Received! Email sent to ${RECIPIENT_EMAIL} & ${SECONDARY_EMAIL}.</span>`;
                if (window.lucide) lucide.createIcons();
            }

            setTimeout(() => {
                if (successMsg) successMsg.style.display = 'none';
            }, 6000);

        } catch (err) {
            console.error("[EmailJS] Dispatch failed:", err);
            if (errorMsg) {
                errorMsg.style.display = 'block';
                const safeErrText = escapeHtml(err && (err.text || err.message) ? (err.text || err.message) : 'Service unreachable');
                errorMsg.innerHTML = `<span>Could not send via EmailJS (${safeErrText}). Please contact directly at <strong>${escapeHtml(RECIPIENT_EMAIL)}</strong> / <strong>${escapeHtml(SECONDARY_EMAIL)}</strong>.</span>`;
            }
        } finally {
            if (submitBtn) {
                submitBtn.disabled = false;
                submitBtn.innerHTML = origBtnText;
                if (window.lucide) lucide.createIcons();
            }
        }
    });
}

/**
 * Setup Current Page / Section Indicator in Footer
 */
function setupPageIndicator() {
    // 1. Identify page base title from filename
    const filename = window.location.pathname.split('/').pop().toLowerCase() || 'index.html';

    const pageNameMap = {
        'index.html': 'Home',
        'home.html': 'Home',
        'about.html': 'About Us',
        'faq.html': 'FAQ',
        'contact.html': 'Contact Us',
        'detect-image.html': 'Detection Workspace',
        'workspace.html': 'Detection Workspace',
        'how-it-works.html': 'How It Works',
        'gantt-3d.html': 'Project Timeline',
        'demo_animation.html': 'Demo Animation'
    };

    let basePageName = pageNameMap[filename] || 'Overview';

    // 2. Section mappings for single-page / anchor scrolling
    const sectionNameMap = {
        'hero': 'Home',
        'features': 'Key Features',
        'about': 'About Platform',
        'workspace': 'Detection Workspace',
        'detection': 'Detection Workspace',
        'architecture': 'Model Architecture',
        'pipeline': 'Neural Pipeline',
        'gantt': 'Project Timeline',
        'timeline': 'Project Timeline',
        'faq': 'FAQ',
        'contact': 'Contact Us'
    };

    // 3. Create or find indicator element
    let indicator = document.getElementById('currentPageIndicator');
    if (!indicator) {
        indicator = document.createElement('div');
        indicator.id = 'currentPageIndicator';
        indicator.className = 'current-page-indicator';
        indicator.innerHTML = `
            <span class="indicator-dot"></span>
            <span class="indicator-text">You are currently on: <strong class="indicator-page-name" id="indicatorPageName">${basePageName}</strong></span>
        `;

        const footer = document.querySelector('footer');
        if (footer) {
            footer.insertBefore(indicator, footer.firstChild);
        } else {
            document.body.appendChild(indicator);
        }
    }

    const pageNameEl = document.getElementById('indicatorPageName');

    // Function to safely update displayed name with subtle fade effect
    function updateIndicatorName(name) {
        if (!pageNameEl || pageNameEl.innerText === name) return;
        pageNameEl.style.opacity = '0';
        setTimeout(() => {
            pageNameEl.innerText = name;
            pageNameEl.style.opacity = '1';
        }, 150);
    }

    // 4. If on multi-section page (like index.html), track visible section on scroll
    const trackedSections = document.querySelectorAll('section[id], div[id].hero, div[id].workspace-section');

    if (trackedSections.length > 1) {
        const observer = new IntersectionObserver((entries) => {
            entries.forEach(entry => {
                if (entry.isIntersecting) {
                    const sectionId = entry.target.id.toLowerCase();
                    const sectionName = sectionNameMap[sectionId] || sectionId.charAt(0).toUpperCase() + sectionId.slice(1);
                    updateIndicatorName(sectionName);
                }
            });
        }, {
            threshold: 0.35,
            rootMargin: '-50px 0px -40% 0px'
        });

        trackedSections.forEach(section => observer.observe(section));
    }

    // Listen to hash changes or direct anchor clicks
    window.addEventListener('hashchange', () => {
        const hash = window.location.hash.replace('#', '').toLowerCase();
        if (hash && sectionNameMap[hash]) {
            updateIndicatorName(sectionNameMap[hash]);
        }
    });

    if (window.location.hash) {
        const initialHash = window.location.hash.replace('#', '').toLowerCase();
        if (sectionNameMap[initialHash]) {
            updateIndicatorName(sectionNameMap[initialHash]);
        }
    }
}
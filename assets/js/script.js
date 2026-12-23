
/* ==========================================================
   BATIKVISION AI
   INTERACTIVE HERITAGE ENGINE
   Version 2.0
========================================================== */

(() => {
    "use strict";

    /* ------------------------------------------------------
       01. INITIALIZATION
    ------------------------------------------------------ */

    const canvas = document.getElementById("bv-heritage-canvas");

    if (!canvas) return;

    const ctx = canvas.getContext("2d", {
        alpha: false,
        desynchronized: true
    });

    if (!ctx) return;

    const SETTINGS = {
        particleCount: 42,
        gridSize: 42,
        maxPixelRatio: 2,
        interactionRadius: 130,
        rotationSpeed: 0.00012,
        background: "#101B2D",
        gold: "198,161,91",
        ivory: "245,240,230"
    };

    const reducedMotion = window.matchMedia(
        "(prefers-reduced-motion: reduce)"
    );

    const pointer = {
        x: -1000,
        y: -1000,
        active: false
    };

    let width = 0;
    let height = 0;
    let pixelRatio = 1;
    let frame = 0;
    let animationId = null;
    let isVisible = true;
    let particles = [];
    let lastFrame = 0;

    /* ------------------------------------------------------
       02. UTILITIES
    ------------------------------------------------------ */

    const random = (min, max) =>
        Math.random() * (max - min) + min;

    const clamp = (value, min, max) =>
        Math.max(min, Math.min(max, value));

    const lerp = (start, end, amount) =>
        start + (end - start) * amount;

    /* ------------------------------------------------------
       03. PARTICLE SYSTEM
    ------------------------------------------------------ */

    class Particle {
        constructor() {
            this.reset(true);
        }

        reset(initial = false) {
            this.x = random(0, width);
            this.y = initial
                ? random(0, height)
                : height + random(5, 50);

            this.originX = this.x;
            this.originY = this.y;

            this.radius = random(0.6, 1.8);
            this.speed = random(0.12, 0.38);
            this.opacity = random(0.12, 0.48);

            this.phase = random(0, Math.PI * 2);
            this.drift = random(0.15, 0.45);
        }

        update(time) {
            if (reducedMotion.matches) return;

            this.y -= this.speed;

            this.x += Math.sin(
                time * 0.0004 + this.phase
            ) * this.drift;

            // Mouse interaction
            if (pointer.active) {
                const dx = this.x - pointer.x;
                const dy = this.y - pointer.y;

                const distance = Math.sqrt(dx * dx + dy * dy);

                if (distance < SETTINGS.interactionRadius && distance > 0) {
                    const force = (
                        1 - distance / SETTINGS.interactionRadius
                    ) * 0.9;

                    this.x += (dx / distance) * force;
                    this.y += (dy / distance) * force;
                }
            }

            if (this.y < -10) {
                this.reset();
            }
        }

        draw() {
            ctx.beginPath();

            ctx.arc(
                this.x,
                this.y,
                this.radius,
                0,
                Math.PI * 2
            );

            ctx.fillStyle = `rgba(
                ${SETTINGS.ivory},
                ${this.opacity}
            )`;

            ctx.fill();
        }
    }

    function initializeParticles() {
        const count = Math.min(
            SETTINGS.particleCount,
            Math.floor(width / 15)
        );

        particles = Array.from(
            { length: count },
            () => new Particle()
        );
    }

    /* ------------------------------------------------------
       04. BACKGROUND GRID
    ------------------------------------------------------ */

    function drawGrid() {
        ctx.save();

        ctx.strokeStyle = `rgba(${SETTINGS.gold},0.045)`;
        ctx.lineWidth = 0.7;

        const offset = reducedMotion.matches
            ? 0
            : (frame * 0.025) % SETTINGS.gridSize;

        for (
            let x = -SETTINGS.gridSize;
            x < width + SETTINGS.gridSize;
            x += SETTINGS.gridSize
        ) {
            ctx.beginPath();
            ctx.moveTo(x + offset, 0);
            ctx.lineTo(x + offset, height);
            ctx.stroke();
        }

        for (
            let y = -SETTINGS.gridSize;
            y < height + SETTINGS.gridSize;
            y += SETTINGS.gridSize
        ) {
            ctx.beginPath();
            ctx.moveTo(0, y + offset);
            ctx.lineTo(width, y + offset);
            ctx.stroke();
        }

        ctx.restore();
    }

    /* ------------------------------------------------------
       05. BATIK KAWUNG GEOMETRY
    ------------------------------------------------------ */

    function drawPetal(radius, rotation, scale = 1) {
        ctx.save();

        ctx.rotate(rotation);
        ctx.scale(scale, scale);

        ctx.beginPath();

        ctx.ellipse(
            0,
            -radius * 0.45,
            radius * 0.22,
            radius * 0.48,
            0,
            0,
            Math.PI * 2
        );

        ctx.stroke();

        ctx.restore();
    }

    function drawKawung(x, y, radius, rotation = 0, opacity = 1) {
        ctx.save();

        ctx.translate(x, y);
        ctx.rotate(rotation);

        ctx.strokeStyle = `rgba(${SETTINGS.gold},${0.58 * opacity})`;
        ctx.lineWidth = 1.05;

        // Four main petals
        for (let i = 0; i < 4; i++) {
            drawPetal(radius, i * Math.PI / 2);
        }

        // Inner geometry
        ctx.beginPath();

        ctx.arc(
            0,
            0,
            radius * 0.15,
            0,
            Math.PI * 2
        );

        ctx.fillStyle = `rgba(${SETTINGS.gold},${0.7 * opacity})`;
        ctx.fill();

        // Outer boundary
        ctx.beginPath();

        ctx.arc(
            0,
            0,
            radius * 0.85,
            0,
            Math.PI * 2
        );

        ctx.strokeStyle = `rgba(${SETTINGS.gold},${0.18 * opacity})`;
        ctx.stroke();

        ctx.restore();
    }

    /* ------------------------------------------------------
       06. CENTRAL ORNAMENT
    ------------------------------------------------------ */

    function drawCentralOrnament(time) {
        const centerX = width * 0.77;
        const centerY = height * 0.5;

        const baseRadius = Math.min(
            height * 0.23,
            width * 0.12,
            76
        );

        const rotation = reducedMotion.matches
            ? 0
            : time * SETTINGS.rotationSpeed;

        ctx.save();

        ctx.translate(centerX, centerY);

        // Ambient radial light
        const glow = ctx.createRadialGradient(
            0, 0, 0,
            0, 0, baseRadius * 3.2
        );

        glow.addColorStop(
            0,
            `rgba(${SETTINGS.gold},0.11)`
        );

        glow.addColorStop(
            1,
            `rgba(${SETTINGS.gold},0)`
        );

        ctx.fillStyle = glow;

        ctx.beginPath();
        ctx.arc(0, 0, baseRadius * 3.2, 0, Math.PI * 2);
        ctx.fill();

        // Outer rings
        for (let ring = 1; ring <= 3; ring++) {
            const radius = baseRadius * ring;

            ctx.beginPath();

            ctx.arc(
                0,
                0,
                radius,
                0,
                Math.PI * 2
            );

            ctx.strokeStyle = `rgba(
                ${SETTINGS.gold},
                ${0.24 / ring}
            )`;

            ctx.lineWidth = 0.8;
            ctx.stroke();
        }

        // Rotating ornament layer
        ctx.rotate(rotation);

        for (let ring = 1; ring <= 3; ring++) {
            const radius = baseRadius * ring;
            const count = ring * 12;

            for (let i = 0; i < count; i++) {
                const angle = (
                    Math.PI * 2 * i
                ) / count;

                const x = Math.cos(angle) * radius;
                const y = Math.sin(angle) * radius;

                drawKawung(
                    x,
                    y,
                    Math.max(7, 16 / ring),
                    angle,
                    1 / ring
                );
            }
        }

        drawKawung(
            0,
            0,
            baseRadius * 0.9,
            0,
            1
        );

        ctx.restore();
    }

    /* ------------------------------------------------------
       07. ORBITAL DETAILS
    ------------------------------------------------------ */

    function drawOrbit(time) {
        const centerX = width * 0.77;
        const centerY = height * 0.5;

        const radius = Math.min(height * 0.38, 120);

        ctx.save();

        ctx.translate(centerX, centerY);

        const rotation = reducedMotion.matches
            ? 0
            : -time * 0.00008;

        ctx.rotate(rotation);

        ctx.setLineDash([2, 9]);

        ctx.strokeStyle = `rgba(${SETTINGS.gold},0.35)`;
        ctx.lineWidth = 1;

        ctx.beginPath();
        ctx.arc(0, 0, radius * 1.55, 0, Math.PI * 2);
        ctx.stroke();

        ctx.setLineDash([]);

        for (let i = 0; i < 4; i++) {
            const angle = i * Math.PI / 2;

            const x = Math.cos(angle) * radius * 1.55;
            const y = Math.sin(angle) * radius * 1.55;

            ctx.beginPath();
            ctx.arc(x, y, 2.5, 0, Math.PI * 2);

            ctx.fillStyle = `rgba(${SETTINGS.gold},0.85)`;
            ctx.fill();
        }

        ctx.restore();
    }

    /* ------------------------------------------------------
       08. MOUSE LIGHT
    ------------------------------------------------------ */

    function drawPointerLight() {
        if (!pointer.active) return;

        const gradient = ctx.createRadialGradient(
            pointer.x,
            pointer.y,
            0,
            pointer.x,
            pointer.y,
            130
        );

        gradient.addColorStop(
            0,
            `rgba(${SETTINGS.gold},0.075)`
        );

        gradient.addColorStop(
            1,
            `rgba(${SETTINGS.gold},0)`
        );

        ctx.fillStyle = gradient;

        ctx.fillRect(
            pointer.x - 130,
            pointer.y - 130,
            260,
            260
        );
    }

    /* ------------------------------------------------------
       09. TEXT DETAILS
    ------------------------------------------------------ */

    function drawCanvasLabel() {
        ctx.save();

        ctx.fillStyle = `rgba(${SETTINGS.gold},0.62)`;

        ctx.font = "600 9px DM Sans, sans-serif";
        ctx.textBaseline = "alphabetic";

        ctx.fillText(
            "BATIKVISION / LIVING HERITAGE",
            25,
            height - 23
        );

        ctx.restore();
    }

    /* ------------------------------------------------------
       10. RENDER ENGINE
    ------------------------------------------------------ */

    function render(time = 0) {
        ctx.fillStyle = SETTINGS.background;
        ctx.fillRect(0, 0, width, height);

        drawGrid();
        drawPointerLight();
        drawOrbit(time);
        drawCentralOrnament(time);

        particles.forEach(particle => {
            particle.update(time);
            particle.draw();
        });

        drawCanvasLabel();
    }

    /* ------------------------------------------------------
       11. ANIMATION LOOP
    ------------------------------------------------------ */

    function animate(time) {
        if (!isVisible || reducedMotion.matches) {
            animationId = null;
            render(time);
            return;
        }

        // Limit rendering to approximately 60 FPS
        if (time - lastFrame >= 16) {
            frame++;
            render(time);
            lastFrame = time;
        }

        animationId = requestAnimationFrame(animate);
    }

    function startAnimation() {
        if (
            animationId !== null ||
            !isVisible ||
            reducedMotion.matches
        ) {
            return;
        }

        animationId = requestAnimationFrame(animate);
    }

    function stopAnimation() {
        if (animationId !== null) {
            cancelAnimationFrame(animationId);
            animationId = null;
        }
    }

    /* ------------------------------------------------------
       12. CANVAS RESIZE
    ------------------------------------------------------ */

    function resizeCanvas() {
        const rect = canvas.getBoundingClientRect();

        if (!rect.width || !rect.height) return;

        pixelRatio = Math.min(
            window.devicePixelRatio || 1,
            SETTINGS.maxPixelRatio
        );

        width = rect.width;
        height = rect.height;

        canvas.width = Math.round(width * pixelRatio);
        canvas.height = Math.round(height * pixelRatio);

        ctx.setTransform(
            pixelRatio,
            0,
            0,
            pixelRatio,
            0,
            0
        );

        initializeParticles();
        render(performance.now());
    }

    /* ------------------------------------------------------
       13. INTERACTION
    ------------------------------------------------------ */

    canvas.addEventListener("pointermove", event => {
        const rect = canvas.getBoundingClientRect();

        pointer.x = event.clientX - rect.left;
        pointer.y = event.clientY - rect.top;
        pointer.active = true;
    }, { passive: true });

    canvas.addEventListener("pointerleave", () => {
        pointer.active = false;
    });

    /* ------------------------------------------------------
       14. VISIBILITY OPTIMIZATION
    ------------------------------------------------------ */

    document.addEventListener("visibilitychange", () => {
        isVisible = !document.hidden;

        if (isVisible) {
            startAnimation();
        } else {
            stopAnimation();
        }
    });

    const observer = new IntersectionObserver(entries => {
        const entry = entries[0];

        if (entry.isIntersecting) {
            startAnimation();
        } else {
            stopAnimation();
        }
    });

    observer.observe(canvas);

    /* ------------------------------------------------------
       15. MOTION PREFERENCE
    ------------------------------------------------------ */

    reducedMotion.addEventListener("change", () => {
        stopAnimation();
        render(performance.now());

        if (!reducedMotion.matches) {
            startAnimation();
        }
    });

    /* ------------------------------------------------------
       16. RESIZE OBSERVER
    ------------------------------------------------------ */

    const resizeObserver = new ResizeObserver(() => {
        resizeCanvas();
    });

    resizeObserver.observe(canvas);

    /* ------------------------------------------------------
       17. CLEANUP
    ------------------------------------------------------ */

    window.addEventListener("pagehide", () => {
        stopAnimation();
        observer.disconnect();
        resizeObserver.disconnect();
    }, { once: true });

    /* ------------------------------------------------------
       18. START ENGINE
    ------------------------------------------------------ */

    resizeCanvas();
    startAnimation();

})();

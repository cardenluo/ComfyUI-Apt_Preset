import { app } from "../../scripts/app.js";
import { api } from "../../scripts/api.js";
import { queueOutputNodes } from "./viewMaskAndImgQueueButton.js";

const VIDEO_NODE_NAME = "View_video_compare";
const IMAGE_NODE_NAME = "View_image_compare";

let _aptPointerHooksInited = false;
let _aptPointerDown = false;
let _aptResizeNode = null;
const _aptEnsurePointerHooks = () => {
    if (_aptPointerHooksInited) return;
    _aptPointerHooksInited = true;
    const pickResizeNodeFromMouse = () => {
        try {
            const canvas = app?.canvas;
            const mouse = canvas?.graph_mouse || canvas?.mouse;
            if (!Array.isArray(mouse) || mouse.length < 2) return;
            const selected = canvas?.selected_nodes;
            const nodes = Array.isArray(selected)
                ? selected
                : (selected && typeof selected === "object" ? Object.values(selected) : []);
            for (const node of nodes) {
                if (!node || !Array.isArray(node.pos) || !Array.isArray(node.size)) continue;
                const x1 = node.pos[0] + node.size[0];
                const y1 = node.pos[1] + node.size[1];
                if (mouse[0] < node.pos[0] || mouse[0] > x1 || mouse[1] < node.pos[1] || mouse[1] > y1) continue;
                if (mouse[0] >= x1 - 30 && mouse[1] >= y1 - 30) {
                    _aptResizeNode = node;
                    return;
                }
            }
            const hovered = canvas?.node_over;
            if (hovered && Array.isArray(hovered.pos) && Array.isArray(hovered.size)) {
                const x1 = hovered.pos[0] + hovered.size[0];
                const y1 = hovered.pos[1] + hovered.size[1];
                if (mouse[0] >= x1 - 30 && mouse[1] >= y1 - 30) _aptResizeNode = hovered;
            }
        } catch (error) {}
    };
    const onDown = () => {
        _aptPointerDown = true;
        _aptResizeNode = null;
        pickResizeNodeFromMouse();
    };
    const onMove = () => {
        if (!_aptPointerDown) return;
        pickResizeNodeFromMouse();
    };
    const onUp = () => {
        _aptPointerDown = false;
        _aptResizeNode = null;
    };
    window.addEventListener("pointerdown", onDown, true);
    window.addEventListener("pointermove", onMove, true);
    window.addEventListener("pointerup", onUp, true);
    window.addEventListener("pointercancel", onUp, true);
    window.addEventListener("mousedown", onDown, true);
    window.addEventListener("mousemove", onMove, true);
    window.addEventListener("mouseup", onUp, true);
    window.addEventListener("blur", onUp, true);
};

const _aptTargetNodeHeight = (node, minHeight) => {
    const canvas = app?.canvas;
    const mouse = canvas?.graph_mouse || canvas?.mouse;
    if (_aptPointerDown && _aptResizeNode === node && Array.isArray(mouse) && mouse.length > 1 && Array.isArray(node.pos)) {
        return Math.max(minHeight, mouse[1] - node.pos[1]);
    }
    return Math.max(minHeight, node.size[1]);
};

function getWidget(node, name) {
    return node.widgets?.find((widget) => widget.name === name);
}

function hideWidget(node, name, fixedValue) {
    const widget = getWidget(node, name);
    if (!widget) return;
    if (fixedValue !== undefined) widget.value = fixedValue;
    widget.type = "hidden";
    widget.computeSize = () => [0, -4];
    widget.serializeValue = async () => fixedValue ?? widget.value;
}

function hideImageCompareWidgets(node) {
    hideWidget(node, "split_position");
    hideWidget(node, "opacity");
}

function removeVideoCompareWidgets(node) {
    hideWidget(node, "split_position");
    const obsolete = new Set(["autoplay", "loop"]);
    for (let index = (node.widgets?.length || 0) - 1; index >= 0; index -= 1) {
        if (obsolete.has(node.widgets[index]?.name)) node.widgets.splice(index, 1);
    }
    node.setDirtyCanvas?.(true, true);
}

function videoUrl(info) {
    const params = new URLSearchParams({
        filename: info.filename,
        subfolder: info.subfolder || "",
        type: info.type,
        t: String(Date.now()),
    });
    return api.apiURL(`/view?${params.toString()}`);
}

function formatTime(value) {
    const seconds = Math.max(0, Number(value) || 0);
    const minutes = Math.floor(seconds / 60);
    const remain = Math.floor(seconds % 60);
    return `${String(minutes).padStart(2, "0")}:${String(remain).padStart(2, "0")}`;
}

function createCompareUI(node) {
    const root = document.createElement("div");
    root.style.cssText = "width:100%;height:100%;display:flex;flex-direction:column;gap:6px;color:#ddd;font:12px sans-serif;overflow:hidden;";

    const stage = document.createElement("div");
    stage.style.cssText = "position:relative;flex:1;min-height:260px;background:#080808;overflow:hidden;border:1px solid #444;border-radius:6px;touch-action:none;user-select:none;";

    const videoA = document.createElement("video");
    const videoB = document.createElement("video");
    for (const video of [videoA, videoB]) {
        video.playsInline = true;
        video.preload = "metadata";
        // Some browsers expose <video> through a native compositing layer that
        // consumes drag gestures before the parent DOM widget can see them.
        video.style.cssText = "position:absolute;inset:0;width:100%;height:100%;object-fit:contain;background:#080808;pointer-events:none;";
        stage.appendChild(video);
    }
    videoB.muted = true;

    const divider = document.createElement("div");
    divider.style.cssText = "position:absolute;z-index:3;background:#fff;box-shadow:0 0 5px #000;pointer-events:none;";
    const handle = document.createElement("div");
    handle.textContent = "↔";
    handle.style.cssText = "position:absolute;left:50%;top:50%;transform:translate(-50%,-50%);width:30px;height:30px;border-radius:15px;background:#fff;color:#222;display:flex;align-items:center;justify-content:center;font-size:18px;box-shadow:0 1px 5px #000;";
    divider.appendChild(handle);
    stage.appendChild(divider);

    const labelA = document.createElement("span");
    const labelB = document.createElement("span");
    labelA.textContent = "视频 A";
    labelB.textContent = "视频 B";
    for (const label of [labelA, labelB]) {
        label.style.cssText = "position:absolute;z-index:4;bottom:8px;padding:3px 7px;border-radius:4px;background:#000a;color:#fff;pointer-events:none;";
        stage.appendChild(label);
    }
    labelA.style.left = "8px";
    labelB.style.right = "8px";

    const empty = document.createElement("div");
    empty.textContent = "运行节点后显示视频对比";
    empty.style.cssText = "position:absolute;z-index:5;inset:0;display:flex;align-items:center;justify-content:center;background:#111;color:#999;";
    stage.appendChild(empty);

    const controls = document.createElement("div");
    controls.style.cssText = "display:grid;grid-template-columns:34px 1fr auto 34px 34px;align-items:center;gap:6px;height:30px;";
    const playButton = document.createElement("button");
    const timeline = document.createElement("input");
    const timeLabel = document.createElement("span");
    const muteButton = document.createElement("button");
    const fullscreenButton = document.createElement("button");
    playButton.textContent = "▶";
    muteButton.textContent = "🔇";
    fullscreenButton.textContent = "⛶";
    timeline.type = "range";
    timeline.min = "0";
    timeline.max = "1";
    timeline.step = "0.01";
    timeline.value = "0";
    timeLabel.textContent = "00:00 / 00:00";
    for (const button of [playButton, muteButton, fullscreenButton]) {
        button.style.cssText = "height:26px;padding:0;border:1px solid #555;border-radius:4px;background:#292929;color:#eee;cursor:pointer;";
    }
    controls.append(playButton, timeline, timeLabel, muteButton, fullscreenButton);
    root.append(stage, controls);

    let split = 50;
    let direction = "左右";
    let comparing = false;
    let dragPointerId = null;
    let syncing = false;

    const applySplit = () => {
        if (!comparing) {
            videoA.style.inset = "0";
            videoA.style.width = "100%";
            videoA.style.height = "100%";
            videoA.style.clipPath = "none";
            divider.style.display = "none";
            return;
        }
        const value = Math.max(0, Math.min(100, Number(split) || 0));
        if (direction === "左右平铺" || direction === "双屏") {
            videoA.style.inset = "0 50% 0 0";
            videoA.style.width = "50%";
            videoA.style.height = "100%";
            videoA.style.clipPath = "none";
            videoB.style.inset = "0 0 0 50%";
            videoB.style.width = "50%";
            videoB.style.height = "100%";
            videoB.style.clipPath = "none";
            divider.style.display = "none";
            labelA.style.left = "8px";
            labelA.style.bottom = "8px";
            labelB.style.right = "8px";
            labelB.style.top = "auto";
            labelB.style.bottom = "8px";
            return;
        }
        if (direction === "上下平铺") {
            videoA.style.inset = "0 0 50% 0";
            videoA.style.width = "100%";
            videoA.style.height = "50%";
            videoA.style.clipPath = "none";
            videoB.style.inset = "50% 0 0 0";
            videoB.style.width = "100%";
            videoB.style.height = "50%";
            videoB.style.clipPath = "none";
            divider.style.display = "none";
            labelA.style.bottom = "auto";
            labelA.style.top = "8px";
            labelB.style.top = "auto";
            labelB.style.bottom = "8px";
            return;
        }
        videoA.style.inset = "0";
        videoA.style.width = "100%";
        videoA.style.height = "100%";
        videoA.style.clipPath = "none";
        videoB.style.inset = "0";
        videoB.style.width = "100%";
        videoB.style.height = "100%";
        divider.style.display = "block";
        if (direction === "上下") {
            videoB.style.clipPath = `inset(0 0 ${100 - value}% 0)`;
            divider.style.left = "0";
            divider.style.right = "0";
            divider.style.top = `${value}%`;
            divider.style.bottom = "auto";
            divider.style.height = "2px";
            divider.style.width = "auto";
            divider.style.transform = "translateY(-1px)";
            handle.textContent = "↕";
            labelA.style.bottom = "8px";
            labelB.style.bottom = "auto";
            labelB.style.top = "8px";
        } else {
            videoB.style.clipPath = `inset(0 ${100 - value}% 0 0)`;
            divider.style.top = "0";
            divider.style.bottom = "0";
            divider.style.left = `${value}%`;
            divider.style.right = "auto";
            divider.style.width = "2px";
            divider.style.height = "auto";
            divider.style.transform = "translateX(-1px)";
            handle.textContent = "↔";
            labelA.style.bottom = "8px";
            labelB.style.top = "auto";
            labelB.style.bottom = "8px";
        }
    };

    const setSplitFromPointer = (event) => {
        if (["左右平铺", "上下平铺", "双屏"].includes(direction)) return;
        const rect = stage.getBoundingClientRect();
        split = direction === "上下"
            ? ((event.clientY - rect.top) / rect.height) * 100
            : ((event.clientX - rect.left) / rect.width) * 100;
        split = Math.max(0, Math.min(100, split));
        const widget = getWidget(node, "split_position");
        if (widget) widget.value = Math.round(split * 10) / 10;
        applySplit();
        node.setDirtyCanvas?.(true, true);
    };

    const stopPointerEvent = (event) => {
        if (event.cancelable) event.preventDefault();
        event.stopPropagation();
    };

    const finishSplitDrag = (event) => {
        if (dragPointerId === null) return;
        if (event?.pointerId != null && event.pointerId !== dragPointerId) return;
        const pointerId = dragPointerId;
        dragPointerId = null;
        try {
            if (stage.hasPointerCapture?.(pointerId)) stage.releasePointerCapture(pointerId);
        } catch {
            // Window-level pointer listeners are the compatibility fallback.
        }
        if (event) stopPointerEvent(event);
    };

    const moveSplitDrag = (event) => {
        if (dragPointerId === null || event.pointerId !== dragPointerId) return;
        stopPointerEvent(event);
        setSplitFromPointer(event);
    };

    stage.addEventListener("pointerdown", (event) => {
        if (["左右平铺", "上下平铺", "双屏"].includes(direction)) return;
        if (event.isPrimary === false || (event.pointerType === "mouse" && event.button !== 0)) return;
        dragPointerId = event.pointerId;
        stopPointerEvent(event);
        try {
            stage.setPointerCapture?.(event.pointerId);
        } catch {
            // Older Safari/WebViews may expose PointerEvent without capture.
        }
        setSplitFromPointer(event);
    });
    window.addEventListener("pointermove", moveSplitDrag, true);
    window.addEventListener("pointerup", finishSplitDrag, true);
    window.addEventListener("pointercancel", finishSplitDrag, true);
    window.addEventListener("blur", finishSplitDrag, true);

    const syncVideoB = (force = false) => {
        if (!comparing) return;
        if (!Number.isFinite(videoA.currentTime)) return;
        if (force || Math.abs(videoB.currentTime - videoA.currentTime) > 0.08) {
            videoB.currentTime = Math.min(videoA.currentTime, videoB.duration || videoA.currentTime);
        }
        videoB.playbackRate = videoA.playbackRate;
    };

    const updateTime = () => {
        const duration = Number.isFinite(videoA.duration) ? videoA.duration : 0;
        timeline.max = String(duration || 1);
        timeline.value = String(videoA.currentTime || 0);
        timeLabel.textContent = `${formatTime(videoA.currentTime)} / ${formatTime(duration)}`;
        if (!videoA.paused) syncVideoB();
    };

    const playBoth = async () => {
        syncVideoB(true);
        try {
            await Promise.all(comparing ? [videoA.play(), videoB.play()] : [videoA.play()]);
            playButton.textContent = "❚❚";
        } catch {
            pauseBoth();
        }
    };

    const pauseBoth = () => {
        videoA.pause();
        videoB.pause();
        playButton.textContent = "▶";
    };

    playButton.addEventListener("click", () => videoA.paused ? playBoth() : pauseBoth());
    timeline.addEventListener("input", () => {
        syncing = true;
        videoA.currentTime = Number(timeline.value);
        syncVideoB(true);
        updateTime();
        syncing = false;
    });
    muteButton.addEventListener("click", () => {
        videoA.muted = !videoA.muted;
        muteButton.textContent = videoA.muted ? "🔇" : "🔊";
    });
    fullscreenButton.addEventListener("click", () => stage.requestFullscreen?.());
    videoA.addEventListener("timeupdate", () => { if (!syncing) updateTime(); });
    videoA.addEventListener("seeked", () => syncVideoB(true));
    videoA.addEventListener("pause", () => { videoB.pause(); playButton.textContent = "▶"; });
    videoA.addEventListener("ended", () => {
        videoA.currentTime = 0;
        videoB.currentTime = 0;
        playBoth();
    });

    const bindWidget = (name, callback) => {
        const widget = getWidget(node, name);
        if (!widget) return;
        const original = widget.callback;
        widget.callback = function (value) {
            original?.apply(this, arguments);
            callback(value);
        };
    };
    bindWidget("direction", (value) => { direction = value; applySplit(); });
    bindWidget("split_position", (value) => { split = value; applySplit(); });

    const load = (data) => {
        pauseBoth();
        direction = data.direction || getWidget(node, "direction")?.value || "左右";
        split = data.split_position ?? getWidget(node, "split_position")?.value ?? 50;
        videoA.loop = false;
        videoB.loop = false;
        const hasA = Boolean(data.video_a);
        const hasB = Boolean(data.video_b);
        comparing = hasA && hasB;
        videoA.removeAttribute("src");
        videoB.removeAttribute("src");
        if (hasA) videoA.src = videoUrl(data.video_a);
        else if (hasB) videoA.src = videoUrl(data.video_b);
        if (hasA && hasB) videoB.src = videoUrl(data.video_b);
        videoA.style.display = hasA || hasB ? "block" : "none";
        videoB.style.display = hasA && hasB ? "block" : "none";
        labelA.style.display = hasA || hasB ? "block" : "none";
        labelB.style.display = hasA && hasB ? "block" : "none";
        empty.style.display = hasA || hasB ? "none" : "flex";
        applySplit();
        updateTime();
        videoA.muted = true;
        muteButton.textContent = "🔇";
        if (hasA && hasB) Promise.all([
            new Promise((resolve) => videoA.addEventListener("canplay", resolve, { once: true })),
            new Promise((resolve) => videoB.addEventListener("canplay", resolve, { once: true })),
        ]).then(playBoth);
    };

    const destroy = () => {
        finishSplitDrag();
        window.removeEventListener("pointermove", moveSplitDrag, true);
        window.removeEventListener("pointerup", finishSplitDrag, true);
        window.removeEventListener("pointercancel", finishSplitDrag, true);
        window.removeEventListener("blur", finishSplitDrag, true);
        pauseBoth();
        for (const video of [videoA, videoB]) {
            video.removeAttribute("src");
            video.load();
        }
    };

    applySplit();
    return { root, load, destroy };
}

function createImageCompareUI(node) {
    const root = document.createElement("div");
    root.style.cssText = "width:100%;height:100%;display:flex;flex-direction:column;gap:6px;color:#ddd;font:12px sans-serif;overflow:hidden;";

    const stage = document.createElement("div");
    stage.style.cssText = "position:relative;flex:1;min-height:280px;background:#080808;overflow:hidden;border:1px solid #444;border-radius:6px;touch-action:none;user-select:none;";
    const imageA = document.createElement("img");
    const imageB = document.createElement("img");
    for (const image of [imageA, imageB]) {
        image.draggable = false;
        image.style.cssText = "position:absolute;inset:0;width:100%;height:100%;object-fit:contain;background:#080808;pointer-events:none;";
        stage.appendChild(image);
    }

    const divider = document.createElement("div");
    divider.style.cssText = "position:absolute;z-index:3;background:#fff;box-shadow:0 0 5px #000;pointer-events:none;";
    const handle = document.createElement("div");
    handle.style.cssText = "position:absolute;left:50%;top:50%;transform:translate(-50%,-50%);width:30px;height:30px;border-radius:15px;background:#fff;color:#222;display:flex;align-items:center;justify-content:center;font-size:18px;box-shadow:0 1px 5px #000;";
    divider.appendChild(handle);
    stage.appendChild(divider);

    const labelA = document.createElement("span");
    const labelB = document.createElement("span");
    labelA.textContent = "图片 A";
    labelB.textContent = "图片 B";
    for (const label of [labelA, labelB]) {
        label.style.cssText = "position:absolute;z-index:4;bottom:8px;padding:3px 7px;border-radius:4px;background:#000a;color:#fff;pointer-events:none;";
        stage.appendChild(label);
    }
    labelA.style.left = "8px";
    labelB.style.right = "8px";

    const empty = document.createElement("div");
    empty.textContent = "点击 update 显示图像对比";
    empty.style.cssText = "position:absolute;z-index:5;inset:0;display:flex;align-items:center;justify-content:center;background:#111;color:#999;";
    stage.appendChild(empty);

    const opacityRow = document.createElement("div");
    opacityRow.style.cssText = "display:grid;grid-template-columns:auto 1fr 42px 34px;align-items:center;gap:7px;height:30px;";
    const opacityLabel = document.createElement("span");
    const opacitySlider = document.createElement("input");
    const opacityValue = document.createElement("span");
    const fullscreenButton = document.createElement("button");
    opacityLabel.textContent = "上层透明度";
    opacitySlider.type = "range";
    opacitySlider.min = "0";
    opacitySlider.max = "1";
    opacitySlider.step = "0.01";
    opacitySlider.value = "1";
    opacityValue.textContent = "100%";
    fullscreenButton.textContent = "⛶";
    fullscreenButton.style.cssText = "height:26px;padding:0;border:1px solid #555;border-radius:4px;background:#292929;color:#eee;cursor:pointer;";
    opacityRow.append(opacityLabel, opacitySlider, opacityValue, fullscreenButton);
    root.append(stage, opacityRow);

    let split = 50;
    let direction = "左右";
    let comparing = false;
    let splitPointerId = null;

    const applySplit = () => {
        if (!comparing) {
            imageA.style.inset = "0";
            imageA.style.width = "100%";
            imageA.style.height = "100%";
            imageA.style.clipPath = "none";
            divider.style.display = "none";
            opacityRow.style.display = "none";
            return;
        }
        const value = Math.max(0, Math.min(100, Number(split) || 0));
        if (direction === "左右平铺" || direction === "左右图平铺") {
            imageA.style.inset = "0 50% 0 0";
            imageA.style.width = "50%";
            imageA.style.height = "100%";
            imageA.style.clipPath = "none";
            imageB.style.inset = "0 0 0 50%";
            imageB.style.width = "50%";
            imageB.style.height = "100%";
            imageB.style.clipPath = "none";
            imageB.style.opacity = "1";
            divider.style.display = "none";
            labelA.style.left = "8px";
            labelA.style.bottom = "8px";
            labelB.style.right = "8px";
            labelB.style.top = "auto";
            labelB.style.bottom = "8px";
            opacityRow.style.display = "none";
            return;
        }
        if (direction === "上下平铺") {
            imageA.style.inset = "0 0 50% 0";
            imageA.style.width = "100%";
            imageA.style.height = "50%";
            imageA.style.clipPath = "none";
            imageB.style.inset = "50% 0 0 0";
            imageB.style.width = "100%";
            imageB.style.height = "50%";
            imageB.style.clipPath = "none";
            imageB.style.opacity = "1";
            divider.style.display = "none";
            labelB.style.top = "auto";
            labelB.style.bottom = "8px";
            opacityRow.style.display = "none";
            return;
        }
        imageA.style.inset = "0";
        imageA.style.width = "100%";
        imageA.style.height = "100%";
        imageA.style.clipPath = "none";
        imageB.style.inset = "0";
        imageB.style.width = "100%";
        imageB.style.height = "100%";
        divider.style.display = "block";
        opacityRow.style.display = "grid";
        if (direction === "上下") {
            imageB.style.clipPath = `inset(0 0 ${100 - value}% 0)`;
            divider.style.left = "0";
            divider.style.right = "0";
            divider.style.top = `${value}%`;
            divider.style.bottom = "auto";
            divider.style.width = "auto";
            divider.style.height = "2px";
            divider.style.transform = "translateY(-1px)";
            handle.textContent = "↕";
            labelB.style.top = "8px";
            labelB.style.bottom = "auto";
        } else {
            imageB.style.clipPath = `inset(0 ${100 - value}% 0 0)`;
            divider.style.top = "0";
            divider.style.bottom = "0";
            divider.style.left = `${value}%`;
            divider.style.right = "auto";
            divider.style.width = "2px";
            divider.style.height = "auto";
            divider.style.transform = "translateX(-1px)";
            handle.textContent = "↔";
            labelB.style.top = "auto";
            labelB.style.bottom = "8px";
        }
    };

    const applyOpacity = (value) => {
        const opacity = Math.max(0, Math.min(1, Number(value) || 0));
        imageB.style.opacity = ["左右平铺", "上下平铺", "左右图平铺"].includes(direction) ? "1" : String(opacity);
        opacitySlider.value = String(opacity);
        opacityValue.textContent = `${Math.round(opacity * 100)}%`;
    };

    const setSplitFromPointer = (event) => {
        if (!comparing) return;
        const rect = stage.getBoundingClientRect();
        split = direction === "上下"
            ? ((event.clientY - rect.top) / rect.height) * 100
            : ((event.clientX - rect.left) / rect.width) * 100;
        split = Math.max(0, Math.min(100, split));
        const widget = getWidget(node, "split_position");
        if (widget) widget.value = Math.round(split * 10) / 10;
        applySplit();
        node.setDirtyCanvas?.(true, true);
    };
    stage.addEventListener("pointerdown", (event) => {
        if (!comparing || ["左右平铺", "上下平铺", "左右图平铺"].includes(direction) || event.isPrimary === false || (event.pointerType === "mouse" && event.button !== 0)) return;
        splitPointerId = event.pointerId;
        event.preventDefault();
        event.stopPropagation();
        stage.setPointerCapture?.(event.pointerId);
        setSplitFromPointer(event);
    });
    stage.addEventListener("pointermove", (event) => {
        if (event.pointerId !== splitPointerId) return;
        event.preventDefault();
        event.stopPropagation();
        setSplitFromPointer(event);
    });
    const finishSplitDrag = (event) => {
        if (event.pointerId !== splitPointerId) return;
        splitPointerId = null;
        event.preventDefault();
        event.stopPropagation();
    };
    stage.addEventListener("pointerup", finishSplitDrag);
    stage.addEventListener("pointercancel", finishSplitDrag);

    opacitySlider.addEventListener("input", () => {
        const widget = getWidget(node, "opacity");
        if (widget) widget.value = Number(opacitySlider.value);
        applyOpacity(opacitySlider.value);
        node.setDirtyCanvas?.(true, true);
    });
    fullscreenButton.addEventListener("click", () => stage.requestFullscreen?.());

    const bindWidget = (name, callback) => {
        const widget = getWidget(node, name);
        if (!widget) return;
        const original = widget.callback;
        widget.callback = function (value) {
            original?.apply(this, arguments);
            callback(value);
        };
    };
    bindWidget("direction", (value) => { direction = value; applySplit(); applyOpacity(opacitySlider.value); });
    bindWidget("split_position", (value) => { split = value; applySplit(); });
    bindWidget("opacity", applyOpacity);

    const load = (data) => {
        direction = data.direction || getWidget(node, "direction")?.value || "左右";
        split = data.split_position ?? getWidget(node, "split_position")?.value ?? 50;
        const hasImageA = Boolean(data.image_a);
        const hasImageB = Boolean(data.image_b);
        const hasImage = hasImageA || hasImageB;
        comparing = hasImageA && hasImageB;

        imageA.removeAttribute("src");
        imageB.removeAttribute("src");
        if (hasImageA) imageA.src = videoUrl(data.image_a);
        else if (hasImageB) imageA.src = videoUrl(data.image_b);
        if (comparing) imageB.src = videoUrl(data.image_b);

        imageA.style.display = hasImage ? "block" : "none";
        imageA.style.opacity = "1";
        imageB.style.display = comparing ? "block" : "none";
        divider.style.display = comparing ? "block" : "none";
        labelA.style.display = hasImage ? "block" : "none";
        labelA.textContent = hasImageA ? "图片 A" : "图片 B";
        labelB.style.display = comparing ? "block" : "none";
        empty.style.display = hasImage ? "none" : "flex";

        applySplit();
        if (comparing) applyOpacity(data.opacity ?? getWidget(node, "opacity")?.value ?? 1);
    };

    direction = getWidget(node, "direction")?.value || direction;
    split = getWidget(node, "split_position")?.value ?? split;
    applySplit();
    applyOpacity(getWidget(node, "opacity")?.value ?? 1);
    return { root, load };
}

app.registerExtension({
    name: "Apt_Preset.View_video_compare",

    async beforeRegisterNodeDef(nodeType, nodeData) {
        if (nodeData.name === IMAGE_NODE_NAME) {
            const onNodeCreated = nodeType.prototype.onNodeCreated;
            nodeType.prototype.onNodeCreated = function () {
                onNodeCreated?.apply(this, arguments);
                hideImageCompareWidgets(this);

                const MIN_NODE_WIDTH = 540;
                const MIN_NODE_HEIGHT = 500;
                _aptEnsurePointerHooks();
                this.resizable = true;
                this.min_size = [MIN_NODE_WIDTH, MIN_NODE_HEIGHT];

                const updateButton = this.addWidget("button", "update", "queue", () => queueOutputNodes([this]));
                updateButton.options = { ...updateButton.options, class: "queue-button" };
                const ui = createImageCompareUI(this);
                this._imageCompareUI = ui;
                const widget = this.addDOMWidget("image_compare", "image_compare", ui.root, {
                    serialize: false,
                    hideOnZoom: false,
                });

                const nodeInstance = this;
                const IMAGEUI_DEFAULT_HEIGHT = 370;
                let imageUIHeight = IMAGEUI_DEFAULT_HEIGHT;
                widget.computeSize = function (width) {
                    return [width, imageUIHeight];
                };
                const IMAGEUI_CHROME_HEIGHT = Math.max(0, (typeof nodeInstance.computeSize === "function"
                    ? nodeInstance.computeSize()[1]
                    : nodeInstance.size[1]) - IMAGEUI_DEFAULT_HEIGHT);
                const syncImageUIHeight = () => {
                    imageUIHeight = Math.max(120, _aptTargetNodeHeight(nodeInstance, MIN_NODE_HEIGHT) - IMAGEUI_CHROME_HEIGHT - 8);
                };
                nodeInstance._aptSyncUIHeight = syncImageUIHeight;
                const onResize = nodeInstance.onResize;
                nodeInstance.onResize = function (size) {
                    const result = onResize?.apply(this, arguments);
                    syncImageUIHeight();
                    return result;
                };

                this.setSize([Math.max(this.size[0], MIN_NODE_WIDTH), Math.max(this.size[1], MIN_NODE_HEIGHT)]);
                syncImageUIHeight();
                requestAnimationFrame(() => app.canvas?.setDirty(true, true));
            };

            const onConfigure = nodeType.prototype.onConfigure;
            nodeType.prototype.onConfigure = function () {
                const result = onConfigure?.apply(this, arguments);
                hideImageCompareWidgets(this);
                this._aptSyncUIHeight?.();
                return result;
            };

            const onExecuted = nodeType.prototype.onExecuted;
            nodeType.prototype.onExecuted = function (message) {
                onExecuted?.apply(this, arguments);
                const data = message?.image_compare?.[0];
                if (data) this._imageCompareUI?.load(data);
            };
            return;
        }

        if (nodeData.name !== VIDEO_NODE_NAME) return;

        const onNodeCreated = nodeType.prototype.onNodeCreated;
        nodeType.prototype.onNodeCreated = function () {
            onNodeCreated?.apply(this, arguments);
            removeVideoCompareWidgets(this);

            const MIN_NODE_WIDTH = 540;
            const MIN_NODE_HEIGHT = 500;
            _aptEnsurePointerHooks();
            this.resizable = true;
            this.min_size = [MIN_NODE_WIDTH, MIN_NODE_HEIGHT];

            const updateButton = this.addWidget("button", "update", "queue", () => queueOutputNodes([this]));
            updateButton.options = { ...updateButton.options, class: "queue-button" };
            const ui = createCompareUI(this);
            this._videoCompareUI = ui;
            const widget = this.addDOMWidget("video_compare", "video_compare", ui.root, {
                serialize: false,
                hideOnZoom: false,
            });

            const nodeInstance = this;
            const VIDEOUI_DEFAULT_HEIGHT = 370;
            let videoUIHeight = VIDEOUI_DEFAULT_HEIGHT;
            widget.computeSize = function (width) {
                return [width, videoUIHeight];
            };
            const VIDEOUI_CHROME_HEIGHT = Math.max(0, (typeof nodeInstance.computeSize === "function"
                ? nodeInstance.computeSize()[1]
                : nodeInstance.size[1]) - VIDEOUI_DEFAULT_HEIGHT);
            const syncVideoUIHeight = () => {
                videoUIHeight = Math.max(120, _aptTargetNodeHeight(nodeInstance, MIN_NODE_HEIGHT) - VIDEOUI_CHROME_HEIGHT - 8);
            };
            nodeInstance._aptSyncUIHeight = syncVideoUIHeight;
            const onResize = nodeInstance.onResize;
            nodeInstance.onResize = function (size) {
                const result = onResize?.apply(this, arguments);
                syncVideoUIHeight();
                return result;
            };

            this.setSize([Math.max(this.size[0], MIN_NODE_WIDTH), Math.max(this.size[1], MIN_NODE_HEIGHT)]);
            syncVideoUIHeight();
            requestAnimationFrame(() => app.canvas?.setDirty(true, true));
            removeVideoCompareWidgets(this);
            setTimeout(() => removeVideoCompareWidgets(this), 0);
        };

        const onConfigure = nodeType.prototype.onConfigure;
        nodeType.prototype.onConfigure = function () {
                const result = onConfigure?.apply(this, arguments);
                removeVideoCompareWidgets(this);
                setTimeout(() => removeVideoCompareWidgets(this), 0);
                this._aptSyncUIHeight?.();
                return result;
        };

        const onExecuted = nodeType.prototype.onExecuted;
        nodeType.prototype.onExecuted = function (message) {
            onExecuted?.apply(this, arguments);
            const data = message?.video_compare?.[0];
            if (data) this._videoCompareUI?.load(data);
        };

        const onRemoved = nodeType.prototype.onRemoved;
        nodeType.prototype.onRemoved = function () {
            this._videoCompareUI?.destroy();
            onRemoved?.apply(this, arguments);
        };
    },
});

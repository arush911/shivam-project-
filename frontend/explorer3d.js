/**
 * Interactive Three.js 3D Knowledge Graph Explorer
 * Renders unified cross-document entities, document anchor nodes, extracted/inferred edges,
 * conflicts, and uncertain candidate matches with orbit/pan/zoom/drag/raycast selection
 * and camera fly-to focusing. Zero external APIs or NLP dependencies.
 */
(function (global) {
  "use strict";

  const TYPE_COLORS = {
    person: 0x3b82f6,        // Blue
    organization: 0x10b981,  // Emerald
    location: 0xf59e0b,      // Amber
    system_device: 0x06b6d4, // Cyan
    concept_metric: 0xa855f7,// Purple
    entity: 0x64748b,        // Slate
    document: 0xec4899,      // Rose (document hub anchor)
  };

  const EDGE_COLORS = {
    extracted: 0x60a5fa,
    cross_doc: 0x10b981,
    inferred: 0xf59e0b,
    conflict: 0xef4444,
    possible_match: 0xc084fc,
    doc_link: 0x94a3b8,
    path_highlight: 0xfacc15,
  };

  class KGExplorer3D {
    constructor(containerEl, opts = {}) {
      this.container = containerEl;
      this.onSelectNode = opts.onSelectNode || (() => {});
      this.onSelectEdge = opts.onSelectEdge || (() => {});
      this.onSelectDoc = opts.onSelectDoc || (() => {});
      this.onHover = opts.onHover || (() => {});

      this.hasWebGL = typeof global.THREE !== "undefined";
      this.renderer = null;
      this.scene = null;
      this.camera = null;
      this.raycaster = null;
      this.animFrame = null;

      this.nodes = [];
      this.edges = [];
      this.nodeById = new Map();
      this.meshToNode = new Map();
      this.lineToEdge = new Map();
      this.edgePickMeshes = [];
      this.nodeMeshes = [];
      this.labelSprites = [];

      this.selectedNodeId = null;
      this.selectedEdgeId = null;
      this.highlightedNodeIds = new Set();
      this.highlightedEdgeIds = new Set();
      this.showLabels = true;
      this.showDocNodes = false;
      this.physicsPaused = false;
      this.simTicks = 0;

      // Spherical orbit camera state
      this.target = { x: 0, y: 0, z: 0 };
      this.camGoalTarget = null;
      this.theta = 0.65;
      this.phi = 1.18;
      this.radius = 290;
      this.goalRadius = null;

      this._dragMode = null; // "orbit" | "pan" | "node"
      this._dragNode = null;
      this._downPos = { x: 0, y: 0 };
      this._lastPos = { x: 0, y: 0 };
      this._moved = false;
      this._initDone = false;

      this._initThree();
    }

    _isDarkTheme() {
      return document.documentElement.getAttribute("data-theme") === "dark";
    }

    _initThree() {
      if (!this.hasWebGL || !this.container) return;
      const THREE = global.THREE;
      const w = Math.max(320, this.container.clientWidth || 720);
      const h = Math.max(320, this.container.clientHeight || 520);

      try {
        this.renderer = new THREE.WebGLRenderer({ antialias: true, alpha: true, powerPreference: "high-performance" });
      } catch (err) {
        this.hasWebGL = false;
        this.renderer = null;
        return;
      }

      this.renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
      this.renderer.setSize(w, h);
      this.container.innerHTML = "";
      this.container.appendChild(this.renderer.domElement);
      this.renderer.domElement.style.display = "block";
      this.renderer.domElement.style.width = "100%";
      this.renderer.domElement.style.height = "100%";
      this.renderer.domElement.style.cursor = "grab";

      this.scene = new THREE.Scene();
      this.camera = new THREE.PerspectiveCamera(50, w / h, 1, 4000);
      this.raycaster = new THREE.Raycaster();
      this.raycaster.params.Line = { threshold: 6 };

      const amb = new THREE.AmbientLight(0xffffff, 0.72);
      this.scene.add(amb);
      const dir1 = new THREE.DirectionalLight(0xffffff, 0.78);
      dir1.position.set(160, 240, 180);
      this.scene.add(dir1);
      const dir2 = new THREE.DirectionalLight(0x93c5fd, 0.35);
      dir2.position.set(-180, -140, -140);
      this.scene.add(dir2);

      this._bindEvents();
      this._updateCamera();
      this._initDone = true;
      this._animate();
    }

    _updateSceneBackground() {
      if (!this.scene || !this.hasWebGL) return;
      const dark = this._isDarkTheme();
      this.scene.background = new global.THREE.Color(dark ? 0x0b1220 : 0xf8fafc);
    }

    resize() {
      if (!this.renderer || !this.camera || !this.container) return;
      const w = Math.max(300, this.container.clientWidth || 720);
      const h = Math.max(320, this.container.clientHeight || 520);
      this.camera.aspect = w / h;
      this.camera.updateProjectionMatrix();
      this.renderer.setSize(w, h);
    }

    _makeLabelSprite(text, isDark, highlight = false) {
      const THREE = global.THREE;
      const canvas = document.createElement("canvas");
      const ctx = canvas.getContext("2d");
      const label = text.length > 26 ? text.slice(0, 24) + "..." : text;
      ctx.font = "600 22px Inter, system-ui, sans-serif";
      const tw = Math.ceil(ctx.measureText(label).width) + 20;
      canvas.width = Math.max(64, tw);
      canvas.height = 36;
      ctx.font = "600 22px Inter, system-ui, sans-serif";
      ctx.fillStyle = isDark ? "rgba(15, 23, 42, 0.84)" : "rgba(255, 255, 255, 0.88)";
      ctx.fillRect(0, 2, canvas.width, 32);
      ctx.strokeStyle = highlight ? "#f59e0b" : (isDark ? "rgba(148,163,184,0.35)" : "rgba(100,116,139,0.28)");
      ctx.lineWidth = 2;
      ctx.strokeRect(1, 3, canvas.width - 2, 30);
      ctx.fillStyle = highlight ? "#d97706" : (isDark ? "#f1f5f9" : "#0f172a");
      ctx.textBaseline = "middle";
      ctx.textAlign = "center";
      ctx.fillText(label, canvas.width / 2, 19);

      const tex = new THREE.CanvasTexture(canvas);
      const mat = new THREE.SpriteMaterial({ map: tex, transparent: true, depthTest: false });
      const sprite = new THREE.Sprite(mat);
      sprite.scale.set(canvas.width * 0.22, 8.2, 1);
      return sprite;
    }

    setData(graphPayload, opts = {}) {
      if (!this.hasWebGL || !this.scene) return;
      const THREE = global.THREE;
      this.showLabels = opts.showLabels !== undefined ? !!opts.showLabels : this.showLabels;
      this.showDocNodes = opts.showDocNodes !== undefined ? !!opts.showDocNodes : this.showDocNodes;

      // Clear previous meshes & dispose geometries/materials safely
      [...this.nodeMeshes, ...this.edgePickMeshes, ...this.labelSprites].forEach((obj) => {
        this.scene.remove(obj);
        if (obj.geometry) obj.geometry.dispose();
        if (obj.material) {
          if (obj.material.map) obj.material.map.dispose();
          obj.material.dispose();
        }
      });
      this.nodes = [];
      this.edges = [];
      this.nodeById.clear();
      this.meshToNode.clear();
      this.lineToEdge.clear();
      this.nodeMeshes = [];
      this.edgePickMeshes = [];
      this.labelSprites = [];

      this._updateSceneBackground();

      const rawNodes = graphPayload.nodes || [];
      const rawEdges = graphPayload.edges || [];
      const rawMatches = graphPayload.possible_match_edges || [];
      const rawDocs = graphPayload.documents || [];

      const count = rawNodes.length;
      rawNodes.forEach((n, idx) => {
        // Fibonacci-sphere initial deterministic 3D placement
        const phiIdx = Math.acos(1 - (2 * (idx + 0.5)) / Math.max(1, count));
        const thetaIdx = Math.PI * (1 + Math.sqrt(5)) * idx;
        const shellR = n.is_cross_doc ? 55 : 105 + (idx % 3) * 18;
        const nodeObj = {
          ...n,
          isDocNode: false,
          x: shellR * Math.sin(phiIdx) * Math.cos(thetaIdx),
          y: shellR * Math.cos(phiIdx),
          z: shellR * Math.sin(phiIdx) * Math.sin(thetaIdx),
          vx: 0,
          vy: 0,
          vz: 0,
          radius: Math.min(11, 4.8 + Math.sqrt(Math.max(1, n.degree || 1)) * 1.4),
        };
        this.nodes.push(nodeObj);
        this.nodeById.set(nodeObj.id, nodeObj);
      });

      if (this.showDocNodes) {
        rawDocs.forEach((d, dIdx) => {
          const ang = (dIdx / Math.max(1, rawDocs.length)) * Math.PI * 2;
          const docNode = {
            id: `DOC::${d.doc_id}`,
            doc_id: d.doc_id,
            label: d.filename || d.doc_id,
            entity_type: "document",
            isDocNode: true,
            is_cross_doc: false,
            degree: d.entity_count || 1,
            x: Math.cos(ang) * 145,
            y: (dIdx % 2 === 0 ? 1 : -1) * 55,
            z: Math.sin(ang) * 145,
            vx: 0,
            vy: 0,
            vz: 0,
            radius: 8.5,
          };
          this.nodes.push(docNode);
          this.nodeById.set(docNode.id, docNode);
        });
      }

      rawEdges.forEach((e) => {
        if (!this.nodeById.has(e.source) || !this.nodeById.has(e.target)) return;
        let kind = "extracted";
        if (e.has_conflict) kind = "conflict";
        else if (e.fact_type === "inferred") kind = "inferred";
        else if (e.is_cross_doc) kind = "cross_doc";
        this.edges.push({ ...e, _kind: kind });
      });

      rawMatches.forEach((m) => {
        if (!this.nodeById.has(m.entity_a_key) || !this.nodeById.has(m.entity_b_key)) return;
        this.edges.push({
          id: m.match_id,
          source: m.entity_a_key,
          target: m.entity_b_key,
          source_label: m.entity_a_label,
          target_label: m.entity_b_label,
          predicate: "possible_match",
          original_predicate: m.reason,
          _kind: "possible_match",
          _match: m,
        });
      });

      if (this.showDocNodes) {
        rawNodes.forEach((n) => {
          (n.doc_ids || []).forEach((did) => {
            const dKey = `DOC::${did}`;
            if (this.nodeById.has(dKey)) {
              this.edges.push({
                id: `DOCLINK::${did}::${n.id}`,
                source: dKey,
                target: n.id,
                source_label: did,
                target_label: n.label,
                predicate: "mentions",
                _kind: "doc_link",
              });
            }
          });
        });
      }

      const dark = this._isDarkTheme();
      const sphereGeo = new THREE.SphereGeometry(1, 20, 16);
      const boxGeo = new THREE.OctahedronGeometry(1.15, 0);

      this.nodes.forEach((n) => {
        const col = TYPE_COLORS[n.entity_type] || TYPE_COLORS.entity;
        const mat = new THREE.MeshStandardMaterial({
          color: col,
          roughness: 0.35,
          metalness: 0.12,
          emissive: n.has_conflict ? 0x7f1d1d : (n.is_cross_doc ? 0x064e3b : 0x000000),
          emissiveIntensity: n.is_cross_doc || n.has_conflict ? 0.38 : 0.0,
        });
        const mesh = new THREE.Mesh(n.isDocNode ? boxGeo : sphereGeo, mat);
        mesh.scale.setScalar(n.radius);
        mesh.position.set(n.x, n.y, n.z);

        // Cross-doc hub or conflict halo ring
        if (n.is_cross_doc || n.has_conflict || n.has_uncertain_match) {
          const ringGeo = new THREE.RingGeometry(1.25, 1.48, 24);
          const ringColor = n.has_conflict ? 0xef4444 : (n.has_uncertain_match ? 0xc084fc : 0x10b981);
          const ringMat = new THREE.MeshBasicMaterial({ color: ringColor, side: THREE.DoubleSide });
          const ring = new THREE.Mesh(ringGeo, ringMat);
          mesh.add(ring);
        }

        this.scene.add(mesh);
        this.nodeMeshes.push(mesh);
        this.meshToNode.set(mesh, n);
        n._mesh = mesh;

        const sprite = this._makeLabelSprite(n.label, dark, !!n.is_cross_doc);
        sprite.position.set(n.x, n.y + n.radius + 6.5, n.z);
        sprite.visible = this.showLabels && (this.nodes.length <= 75 || n.is_cross_doc || n.isDocNode || (n.degree || 0) >= 3);
        this.scene.add(sprite);
        this.labelSprites.push(sprite);
        n._sprite = sprite;
      });

      this.edges.forEach((e) => {
        const src = this.nodeById.get(e.source);
        const tgt = this.nodeById.get(e.target);
        const geo = new THREE.BufferGeometry();
        geo.setAttribute("position", new THREE.Float32BufferAttribute([src.x, src.y, src.z, tgt.x, tgt.y, tgt.z], 3));
        const col = EDGE_COLORS[e._kind] || EDGE_COLORS.extracted;
        const opacity = e._kind === "doc_link" ? 0.22 : (e._kind === "possible_match" ? 0.72 : 0.78);
        const mat = new THREE.LineBasicMaterial({ color: col, transparent: true, opacity });
        const line = new THREE.Line(geo, mat);
        this.scene.add(line);
        this.edgePickMeshes.push(line);
        this.lineToEdge.set(line, e);
        e._line = line;
      });

      this.simTicks = 130;
      this.refreshHighlights();
    }

    setHighlights(nodeIds = [], edgeIds = []) {
      this.highlightedNodeIds = new Set(nodeIds || []);
      this.highlightedEdgeIds = new Set(edgeIds || []);
      this.refreshHighlights();
    }

    focusNode(nodeId) {
      const n = this.nodeById.get(nodeId);
      if (!n) return;
      this.selectedNodeId = nodeId;
      this.selectedEdgeId = null;
      this.camGoalTarget = { x: n.x, y: n.y, z: n.z };
      this.goalRadius = Math.min(this.radius, 145);
      this.refreshHighlights();
    }

    resetCamera() {
      this.camGoalTarget = { x: 0, y: 0, z: 0 };
      this.theta = 0.65;
      this.phi = 1.18;
      this.goalRadius = 290;
    }

    zoomBy(factor) {
      this.radius = Math.max(55, Math.min(950, this.radius * factor));
      this._updateCamera();
    }

    toggleLabels(show) {
      this.showLabels = !!show;
      this.nodes.forEach((n) => {
        if (n._sprite) {
          n._sprite.visible =
            this.showLabels &&
            (this.nodes.length <= 75 || n.is_cross_doc || n.isDocNode || this.highlightedNodeIds.has(n.id) || n.id === this.selectedNodeId || (n.degree || 0) >= 3);
        }
      });
    }

    togglePhysics() {
      this.physicsPaused = !this.physicsPaused;
      if (!this.physicsPaused) this.simTicks = Math.max(this.simTicks, 60);
      return this.physicsPaused;
    }

    refreshHighlights() {
      const hasHighlight = this.highlightedNodeIds.size > 0 || this.highlightedEdgeIds.size > 0 || this.selectedNodeId || this.selectedEdgeId;
      this.nodes.forEach((n) => {
        if (!n._mesh) return;
        const isSel = n.id === this.selectedNodeId || this.highlightedNodeIds.has(n.id);
        const s = isSel ? n.radius * 1.38 : n.radius;
        n._mesh.scale.setScalar(s);
        n._mesh.material.emissiveIntensity = isSel ? 0.72 : (n.is_cross_doc || n.has_conflict ? 0.35 : 0.05);
        if (isSel && n._sprite) n._sprite.visible = this.showLabels;
      });
      this.edges.forEach((e) => {
        if (!e._line) return;
        const isSel = e.id === this.selectedEdgeId || this.highlightedEdgeIds.has(e.id);
        if (isSel) {
          e._line.material.color.setHex(EDGE_COLORS.path_highlight);
          e._line.material.opacity = 1.0;
        } else {
          e._line.material.color.setHex(EDGE_COLORS[e._kind] || EDGE_COLORS.extracted);
          e._line.material.opacity = hasHighlight ? (e._kind === "doc_link" ? 0.1 : 0.28) : (e._kind === "doc_link" ? 0.22 : 0.78);
        }
      });
    }

    _stepPhysics() {
      if (this.physicsPaused || this.simTicks <= 0 || this.nodes.length === 0) return;
      this.simTicks -= 1;

      const N = this.nodes.length;
      const repulsion = 2100;
      const kSpring = 0.018;
      const restLen = 68;
      const damping = 0.78;

      for (let i = 0; i < N; i++) {
        const a = this.nodes[i];
        if (a === this._dragNode) continue;
        // Gentle pull to origin
        a.vx -= a.x * 0.004;
        a.vy -= a.y * 0.004;
        a.vz -= a.z * 0.004;

        for (let j = i + 1; j < N; j++) {
          const b = this.nodes[j];
          const dx = b.x - a.x;
          const dy = b.y - a.y;
          const dz = b.z - a.z;
          const d2 = dx * dx + dy * dy + dz * dz + 16;
          const dist = Math.sqrt(d2);
          const f = repulsion / d2;
          const fx = (dx / dist) * f;
          const fy = (dy / dist) * f;
          const fz = (dz / dist) * f;
          a.vx -= fx;
          a.vy -= fy;
          a.vz -= fz;
          if (b !== this._dragNode) {
            b.vx += fx;
            b.vy += fy;
            b.vz += fz;
          }
        }
      }

      this.edges.forEach((e) => {
        const src = this.nodeById.get(e.source);
        const tgt = this.nodeById.get(e.target);
        if (!src || !tgt) return;
        const dx = tgt.x - src.x;
        const dy = tgt.y - src.y;
        const dz = tgt.z - src.z;
        const dist = Math.sqrt(dx * dx + dy * dy + dz * dz) || 1;
        const targetD = e._kind === "doc_link" ? 95 : restLen;
        const f = (dist - targetD) * kSpring;
        const fx = (dx / dist) * f;
        const fy = (dy / dist) * f;
        const fz = (dz / dist) * f;
        if (src !== this._dragNode) {
          src.vx += fx;
          src.vy += fy;
          src.vz += fz;
        }
        if (tgt !== this._dragNode) {
          tgt.vx -= fx;
          tgt.vy -= fy;
          tgt.vz -= fz;
        }
      });

      this.nodes.forEach((n) => {
        if (n === this._dragNode) return;
        n.vx = Math.max(-6, Math.min(6, n.vx * damping));
        n.vy = Math.max(-6, Math.min(6, n.vy * damping));
        n.vz = Math.max(-6, Math.min(6, n.vz * damping));
        n.x += n.vx;
        n.y += n.vy;
        n.z += n.vz;
      });
      this._syncGeometryPositions();
    }

    _syncGeometryPositions() {
      this.nodes.forEach((n) => {
        if (n._mesh) n._mesh.position.set(n.x, n.y, n.z);
        if (n._sprite) n._sprite.position.set(n.x, n.y + n.radius + 6.5, n.z);
      });
      this.edges.forEach((e) => {
        const src = this.nodeById.get(e.source);
        const tgt = this.nodeById.get(e.target);
        if (!e._line || !src || !tgt) return;
        const attr = e._line.geometry.getAttribute("position");
        attr.setXYZ(0, src.x, src.y, src.z);
        attr.setXYZ(1, tgt.x, tgt.y, tgt.z);
        attr.needsUpdate = true;
      });
    }

    _updateCamera() {
      if (!this.camera) return;
      const sinP = Math.sin(this.phi);
      const cx = this.target.x + this.radius * sinP * Math.cos(this.theta);
      const cy = this.target.y + this.radius * Math.cos(this.phi);
      const cz = this.target.z + this.radius * sinP * Math.sin(this.theta);
      this.camera.position.set(cx, cy, cz);
      this.camera.lookAt(this.target.x, this.target.y, this.target.z);
    }

    _animate() {
      this.animFrame = requestAnimationFrame(() => this._animate());
      if (!this.renderer || !this.scene || !this.camera) return;
      if (this.camGoalTarget) {
        this.target.x += (this.camGoalTarget.x - this.target.x) * 0.14;
        this.target.y += (this.camGoalTarget.y - this.target.y) * 0.14;
        this.target.z += (this.camGoalTarget.z - this.target.z) * 0.14;
        if (
          Math.abs(this.camGoalTarget.x - this.target.x) < 0.4 &&
          Math.abs(this.camGoalTarget.y - this.target.y) < 0.4 &&
          Math.abs(this.camGoalTarget.z - this.target.z) * 1 < 0.4
        ) {
          this.camGoalTarget = null;
        }
        this._updateCamera();
      }
      if (this.goalRadius !== null) {
        this.radius += (this.goalRadius - this.radius) * 0.14;
        if (Math.abs(this.goalRadius - this.radius) < 0.5) this.goalRadius = null;
        this._updateCamera();
      }
      this._stepPhysics();
      this.renderer.render(this.scene, this.camera);
    }

    _pick(clientX, clientY) {
      if (!this.renderer || !this.camera || !this.raycaster) return { node: null, edge: null };
      const rect = this.renderer.domElement.getBoundingClientRect();
      const ndc = {
        x: ((clientX - rect.left) / rect.width) * 2 - 1,
        y: -((clientY - rect.top) / rect.height) * 2 + 1,
      };
      this.raycaster.setFromCamera(ndc, this.camera);
      const nodeHits = this.raycaster.intersectObjects(this.nodeMeshes, false);
      if (nodeHits.length > 0) {
        const hitNode = this.meshToNode.get(nodeHits[0].object) || null;
        if (hitNode) return { node: hitNode, edge: null };
      }
      const edgeHits = this.raycaster.intersectObjects(this.edgePickMeshes, false);
      if (edgeHits.length > 0) {
        const hitEdge = this.lineToEdge.get(edgeHits[0].object) || null;
        if (hitEdge) return { node: null, edge: hitEdge };
      }
      return { node: null, edge: null };
    }

    _bindEvents() {
      const dom = this.renderer.domElement;
      dom.addEventListener("contextmenu", (e) => e.preventDefault());

      dom.addEventListener("pointerdown", (e) => {
        this._downPos = { x: e.clientX, y: e.clientY };
        this._lastPos = { x: e.clientX, y: e.clientY };
        this._moved = false;
        this.camGoalTarget = null;
        this.goalRadius = null;

        const picked = this._pick(e.clientX, e.clientY);
        if (e.button === 0 && !e.shiftKey && picked.node) {
          this._dragMode = "node";
          this._dragNode = picked.node;
          dom.style.cursor = "move";
        } else if (e.button === 2 || e.shiftKey) {
          this._dragMode = "pan";
          dom.style.cursor = "grabbing";
        } else {
          this._dragMode = "orbit";
          dom.style.cursor = "grabbing";
        }
      });

      window.addEventListener("pointermove", (e) => {
        if (!this._dragMode) {
          const picked = this._pick(e.clientX, e.clientY);
          dom.style.cursor = picked.node || picked.edge ? "pointer" : "grab";
          this.onHover(picked, e.clientX, e.clientY);
          return;
        }
        const dx = e.clientX - this._lastPos.x;
        const dy = e.clientY - this._lastPos.y;
        this._lastPos = { x: e.clientX, y: e.clientY };
        if (Math.hypot(e.clientX - this._downPos.x, e.clientY - this._downPos.y) > 4) {
          this._moved = true;
        }
        if (this._dragMode === "orbit") {
          this.theta -= dx * 0.008;
          this.phi = Math.max(0.12, Math.min(Math.PI - 0.12, this.phi - dy * 0.008));
          this._updateCamera();
        } else if (this._dragMode === "pan") {
          const scale = this.radius * 0.0018;
          const sinT = Math.sin(this.theta);
          const cosT = Math.cos(this.theta);
          this.target.x += (-sinT * dx + cosT * dy * 0.6) * scale;
          this.target.z += (cosT * dx + sinT * dy * 0.6) * scale;
          this.target.y += dy * scale;
          this._updateCamera();
        } else if (this._dragMode === "node" && this._dragNode) {
          const scale = this.radius * 0.0022;
          this._dragNode.x += (-Math.sin(this.theta) * dx) * scale;
          this._dragNode.z += (Math.cos(this.theta) * dx) * scale;
          this._dragNode.y -= dy * scale;
          this._syncGeometryPositions();
        }
      });

      window.addEventListener("pointerup", (e) => {
        if (!this._dragMode) return;
        const wasMoved = this._moved;
        this._dragMode = null;
        this._dragNode = null;
        dom.style.cursor = "grab";
        if (!wasMoved) {
          const picked = this._pick(e.clientX, e.clientY);
          if (picked.node) {
            if (picked.node.isDocNode) {
              this.onSelectDoc(picked.node.doc_id);
            } else {
              this.selectedNodeId = picked.node.id;
              this.selectedEdgeId = null;
              this.refreshHighlights();
              this.onSelectNode(picked.node);
            }
          } else if (picked.edge) {
            this.selectedEdgeId = picked.edge.id;
            this.selectedNodeId = null;
            this.refreshHighlights();
            this.onSelectEdge(picked.edge);
          }
        }
      });

      dom.addEventListener(
        "wheel",
        (e) => {
          e.preventDefault();
          const factor = e.deltaY > 0 ? 1.1 : 0.91;
          this.zoomBy(factor);
        },
        { passive: false }
      );

      window.addEventListener("resize", () => this.resize());
    }
  }

  global.KGExplorer3D = KGExplorer3D;
})(window);

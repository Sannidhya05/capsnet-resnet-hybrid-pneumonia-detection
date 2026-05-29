import React, { useState, useEffect, useRef } from "react";

// Default calibrated thresholds from training notebooks
const DEFAULT_THRESHOLDS = {
  resnet18: 0.1302,
  capsnet: 0.4256,
  rescapsnet: 0.4314
};

// Hardcoded model metadata mapping to the paper metrics
const MODEL_METADATA = {
  resnet18: {
    name: "ResNet-18 (Augmented)",
    description: "Standard CNN architecture (ResNet-18) modified for single-channel input and trained with random horizontal flips and rotations to counter overfitting.",
    threshold: 0.1302,
    auc: 0.7136,
    sensitivity: 0.6256,
    specificity: 0.6625,
    confusion_matrix: { tp: 244, tn: 797, fp: 406, fn: 146 }
  },
  capsnet: {
    name: "Capsule Network (Baseline)",
    description: "A standalone Capsule Network baseline consisting of three standard conv layers followed by PrimaryCaps and DigitCaps, utilizing dynamic routing agreement.",
    threshold: 0.4256,
    auc: 0.6790,
    sensitivity: 0.7179,
    specificity: 0.5561,
    confusion_matrix: { tp: 280, tn: 669, fp: 534, fn: 110 }
  },
  rescapsnet: {
    name: "ResCapsNet (CLAHE)",
    description: "A hybrid model integrating ResNet-18 as a convolutional feature extractor, feeding into capsule layers. Trained with CLAHE contrast enhancement.",
    threshold: 0.4314,
    auc: 0.7244,
    sensitivity: 0.6513,
    specificity: 0.6750,
    confusion_matrix: { tp: 254, tn: 812, fp: 391, fn: 136 }
  }
};

export default function App() {
  const [selectedFile, setSelectedFile] = useState(null);
  const [previewUrl, setPreviewUrl] = useState(null);
  const [isLoading, setIsLoading] = useState(false);
  const [errorMessage, setErrorMessage] = useState("");
  const [predictions, setPredictions] = useState(null);
  const [visualizations, setVisualizations] = useState(null);
  const [activeTab, setActiveTab] = useState("grayscale");
  const [dragOver, setDragOver] = useState(false);

  // User-adjustable threshold state initialized to default calibrated ones
  const [thresholds, setThresholds] = useState({ ...DEFAULT_THRESHOLDS });

  const fileInputRef = useRef(null);

  // Clear file states
  const handleClear = () => {
    setSelectedFile(null);
    setPreviewUrl(null);
    setPredictions(null);
    setVisualizations(null);
    setErrorMessage("");
    if (fileInputRef.current) {
      fileInputRef.current.value = "";
    }
  };

  // Process file upload selection
  const processFile = (file) => {
    if (!file) return;
    if (!file.type.match("image.*")) {
      setErrorMessage("Please upload a valid image file (PNG, JPG, JPEG).");
      return;
    }
    setErrorMessage("");
    setSelectedFile(file);
    setPreviewUrl(URL.createObjectURL(file));
    setPredictions(null);
    setVisualizations(null);
  };

  // Drag and drop handlers
  const handleDragOver = (e) => {
    e.preventDefault();
    setDragOver(true);
  };

  const handleDragLeave = () => {
    setDragOver(false);
  };

  const handleDrop = (e) => {
    e.preventDefault();
    setDragOver(false);
    if (e.dataTransfer.files && e.dataTransfer.files[0]) {
      processFile(e.dataTransfer.files[0]);
    }
  };

  // Submit file to backend for inference
  const handleSubmit = async (e) => {
    if (e) e.preventDefault();
    if (!selectedFile) return;
    await runPrediction(selectedFile);
  };

  const runPrediction = async (file) => {
    setIsLoading(true);
    setErrorMessage("");
    const formData = new FormData();
    formData.append("file", file);

    try {
      const response = await fetch("http://localhost:8000/api/predict", {
        method: "POST",
        body: formData,
      });

      if (!response.ok) {
        const errorData = await response.json();
        throw new Error(errorData.detail || "Server error during prediction.");
      }

      const data = await response.json();
      setPredictions(data.predictions);
      setVisualizations(data.visualizations);
    } catch (err) {
      console.error(err);
      setErrorMessage(err.message || "Failed to connect to backend server. Make sure server is running on localhost:8000.");
    } finally {
      setIsLoading(false);
    }
  };

  // Trigger quick load and run for sample images
  const handleLoadSample = async (filename) => {
    setIsLoading(true);
    setErrorMessage("");
    setPredictions(null);
    setVisualizations(null);
    try {
      const url = `http://localhost:8000/samples/${filename}`;
      const response = await fetch(url);
      if (!response.ok) {
        throw new Error("Sample file not found on server.");
      }
      const blob = await response.blob();
      const file = new File([blob], filename, { type: "image/jpeg" });
      setSelectedFile(file);
      setPreviewUrl(URL.createObjectURL(file));
      
      // Auto run prediction
      await runPrediction(file);
    } catch (err) {
      setErrorMessage("Could not load sample image from backend. Verify server is running.");
      setIsLoading(false);
    }
  };

  // Handle threshold slider values
  const handleThresholdChange = (modelKey, val) => {
    setThresholds((prev) => ({
      ...prev,
      [modelKey]: parseFloat(val)
    }));
  };

  // Reset thresholds to paper defaults
  const handleResetThresholds = () => {
    setThresholds({ ...DEFAULT_THRESHOLDS });
  };

  return (
    <div className="dashboard-container">
      {/* Header */}
      <header className="app-header">
        <div className="app-title-container">
          <svg className="upload-icon" style={{ width: "32px", height: "32px", color: "var(--accent-blue)" }} viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2.5">
            <path d="M22 12h-4l-3 9L9 3l-3 9H2" />
          </svg>
          <h1 className="app-title">Chest X-Ray Pneumonia Analyzer</h1>
        </div>
        <p className="app-subtitle">
          An interactive scientific dashboard running ResNet-18, CapsNet, and ResCapsNet models for deep learning comparative diagnosis.
        </p>
        <div className="header-accent-bar"></div>
      </header>

      {/* Main Dashboard Layout */}
      <div className="dashboard-grid">
        {/* Left Control Column */}
        <div style={{ display: "flex", flexDirection: "column", gap: "2rem" }}>
          
          {/* Uploader Card */}
          <div className="glass-card">
            <h2 className="card-title">
              <svg style={{ width: "20px", height: "20px" }} viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2">
                <path d="M21 15v4a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2v-4" />
                <polyline points="17 8 12 3 7 8" />
                <line x1="12" y1="3" x2="12" y2="15" />
              </svg>
              Upload X-Ray Image
            </h2>
            
            <div 
              className={`upload-zone ${dragOver ? "drag-over" : ""}`}
              onDragOver={handleDragOver}
              onDragLeave={handleDragLeave}
              onDrop={handleDrop}
              onClick={() => fileInputRef.current.click()}
            >
              <input 
                type="file" 
                ref={fileInputRef} 
                style={{ display: "none" }} 
                accept="image/*"
                onChange={(e) => processFile(e.target.files[0])}
              />
              
              <svg className="upload-icon" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.5">
                <rect x="3" y="3" width="18" height="18" rx="2" ry="2" />
                <circle cx="8.5" cy="8.5" r="1.5" />
                <polyline points="21 15 16 10 5 21" />
              </svg>
              <p className="upload-text">Drag & drop chest X-ray image here</p>
              <p className="upload-subtext">Supports PNG, JPG, JPEG up to 10MB</p>
            </div>

            {selectedFile && (
              <div className="file-details">
                <svg className="file-icon" style={{ width: "24px", height: "24px" }} viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2">
                  <path d="M14 2H6a2 2 0 0 0-2 2v16a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2V8z" />
                  <polyline points="14 2 14 8 20 8" />
                </svg>
                <div className="file-info">
                  <p className="file-name">{selectedFile.name}</p>
                  <p className="file-size">{(selectedFile.size / 1024).toFixed(1)} KB</p>
                </div>
                <button className="btn-remove" onClick={handleClear} title="Remove image">
                  <svg style={{ width: "16px", height: "16px" }} viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2.5">
                    <line x1="18" y1="6" x2="6" y2="18" />
                    <line x1="6" y1="6" x2="18" y2="18" />
                  </svg>
                </button>
              </div>
            )}

            {errorMessage && (
              <div style={{ marginTop: "1rem", padding: "0.75rem", backgroundColor: "var(--accent-rose-glow)", border: "1px solid rgba(244,63,94,0.2)", borderRadius: "var(--radius-sm)", color: "var(--accent-rose)", fontSize: "0.85rem", display: "flex", gap: "0.5rem", alignItems: "center" }}>
                <svg style={{ width: "18px", height: "18px", flexShrink: 0 }} viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2">
                  <circle cx="12" cy="12" r="10" />
                  <line x1="12" y1="8" x2="12" y2="12" />
                  <line x1="12" y1="16" x2="12.01" y2="16" />
                </svg>
                <span>{errorMessage}</span>
              </div>
            )}

            <button 
              className="btn-submit" 
              onClick={handleSubmit} 
              disabled={!selectedFile || isLoading}
            >
              {isLoading ? (
                <>Running Inference...</>
              ) : (
                <>
                  <svg style={{ width: "18px", height: "18px" }} viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2">
                    <polygon points="5 3 19 12 5 21 5 3" />
                  </svg>
                  Analyze X-Ray
                </>
              )}
            </button>

            {/* Quick Test Samples */}
            <div className="samples-section">
              <p className="section-label">Quick Test with Samples</p>
              <div className="samples-grid">
                <button className="sample-btn" onClick={() => handleLoadSample("sample_normal.jpg")} disabled={isLoading}>
                  <img src="http://localhost:8000/samples/sample_normal.jpg" alt="Normal Sample" className="sample-thumbnail" />
                  <div className="sample-meta">
                    <span className="sample-name">Case #4021</span>
                    <span className="sample-tag tag-normal">Normal</span>
                  </div>
                </button>
                <button className="sample-btn" onClick={() => handleLoadSample("sample_pneumonia.jpg")} disabled={isLoading}>
                  <img src="http://localhost:8000/samples/sample_pneumonia.jpg" alt="Pneumonia Sample" className="sample-thumbnail" />
                  <div className="sample-meta">
                    <span className="sample-name">Case #8195</span>
                    <span className="sample-tag tag-pneumonia">Pneumonia</span>
                  </div>
                </button>
              </div>
            </div>
          </div>

          {/* Threshold sliders panel */}
          <div className="threshold-panel">
            <div className="threshold-header-row">
              <h3 className="threshold-title">
                <svg style={{ width: "18px", height: "18px", color: "var(--accent-indigo)" }} viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2">
                  <circle cx="12" cy="12" r="3" />
                  <path d="M19.4 15a1.65 1.65 0 0 0 .33 1.82l.06.06a2 2 0 1 1-2.83 2.83l-.06-.06a1.65 1.65 0 0 0-1.82-.33 1.65 1.65 0 0 0-1 1.51V21a2 2 0 0 1-4 0v-.09A1.65 1.65 0 0 0 9 19.4a1.65 1.65 0 0 0-1.82.33l-.06.06a2 2 0 1 1-2.83-2.83l.06-.06a1.65 1.65 0 0 0 .33-1.82 1.65 1.65 0 0 0-1.51-1H3a2 2 0 0 1 0-4h.09A1.65 1.65 0 0 0 4.6 9a1.65 1.65 0 0 0-.33-1.82l-.06-.06a2 2 0 1 1 2.83-2.83l.06.06a1.65 1.65 0 0 0 1.82.33H9a1.65 1.65 0 0 0 1-1.51V3a2 2 0 0 1 4 0v.09a1.65 1.65 0 0 0 1 1.51 1.65 1.65 0 0 0 1.82-.33l.06-.06a2 2 0 1 1 2.83 2.83l-.06.06a1.65 1.65 0 0 0-.33 1.82V9a1.65 1.65 0 0 0 1.51 1H21a2 2 0 0 1 0 4h-.09a1.65 1.65 0 0 0-1.51 1z" />
                </svg>
                Decision Thresholds
              </h3>
              <button className="btn-reset" onClick={handleResetThresholds} title="Reset to paper optimized default thresholds">Reset Defaults</button>
            </div>
            <div className="slider-group">
              {Object.keys(DEFAULT_THRESHOLDS).map((modelKey) => (
                <div key={modelKey} className="slider-item">
                  <span className="slider-label">{MODEL_METADATA[modelKey].name}</span>
                  <input 
                    type="range" 
                    min="0.0" 
                    max="1.0" 
                    step="0.01" 
                    value={thresholds[modelKey]} 
                    onChange={(e) => handleThresholdChange(modelKey, e.target.value)}
                    className="custom-slider"
                  />
                  <span className="slider-val">{thresholds[modelKey].toFixed(2)}</span>
                </div>
              ))}
            </div>
          </div>

        </div>

        {/* Right Output Column */}
        <div style={{ display: "flex", flexDirection: "column", gap: "2rem" }}>
          
          {/* Preprocessing Visualizer Card */}
          <div className="glass-card visualizer-card" style={{ minHeight: "440px" }}>
            <div className="visualizer-tabs">
              <button 
                className={`tab-btn ${activeTab === "grayscale" ? "active" : ""}`}
                onClick={() => setActiveTab("grayscale")}
              >
                Grayscale Standardized
              </button>
              <button 
                className={`tab-btn ${activeTab === "clahe" ? "active" : ""}`}
                onClick={() => setActiveTab("clahe")}
              >
                CLAHE Contrast Enhanced
              </button>
            </div>

            <div className="visualizer-display">
              {/* Left visualizer: Uploaded original image */}
              <div className="image-container">
                <span className="image-label">
                  <svg style={{ width: "16px", height: "16px", color: "var(--accent-blue)" }} viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2">
                    <path d="M23 19a2 2 0 0 1-2 2H3a2 2 0 0 1-2-2V8a2 2 0 0 1 2-2h4l2-3h6l2 3h4a2 2 0 0 1 2 2z" />
                    <circle cx="12" cy="13" r="4" />
                  </svg>
                  Original Upload
                </span>
                <div className="image-box">
                  {previewUrl ? (
                    <img src={previewUrl} alt="Original uploaded scan" className="xray-img" />
                  ) : (
                    <div className="image-placeholder">
                      <svg style={{ width: "32px", height: "32px" }} viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.5">
                        <line x1="12" y1="5" x2="12" y2="19" />
                        <line x1="5" y1="12" x2="19" y2="12" />
                      </svg>
                      <p>Upload a chest scan to preview</p>
                    </div>
                  )}
                </div>
              </div>

              {/* Right visualizer: Preprocessed grayscale / CLAHE preview */}
              <div className="image-container">
                <span className="image-label">
                  <svg style={{ width: "16px", height: "16px", color: "var(--accent-indigo)" }} viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2">
                    <circle cx="12" cy="12" r="10" />
                    <path d="M12 2a7 7 0 1 0 10 10" />
                  </svg>
                  Model Representation
                </span>
                <div className="image-box">
                  {isLoading ? (
                    <div className="loading-wrapper">
                      <div className="spinner"></div>
                      <p style={{ fontSize: "0.85rem", color: "var(--text-secondary)" }}>Preprocessing image...</p>
                    </div>
                  ) : visualizations ? (
                    <img 
                      src={activeTab === "grayscale" ? visualizations.grayscale : visualizations.clahe} 
                      alt="Preprocessed X-Ray representation" 
                      className="xray-img" 
                    />
                  ) : (
                    <div className="image-placeholder">
                      <svg style={{ width: "32px", height: "32px" }} viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.5">
                        <rect x="3" y="3" width="18" height="18" rx="2" ry="2" />
                        <circle cx="8.5" cy="8.5" r="1.5" />
                        <polyline points="21 15 16 10 5 21" />
                      </svg>
                      <p>Awaiting model analysis</p>
                    </div>
                  )}
                </div>
              </div>
            </div>
          </div>

          {/* Inference results panel */}
          <div className="glass-card">
            <h2 className="card-title">
              <svg style={{ width: "20px", height: "20px", color: "var(--accent-emerald)" }} viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2">
                <polyline points="22 12 18 12 15 21 9 3 6 12 2 12" />
              </svg>
              Diagnostics & Confidence Comparison
            </h2>

            {isLoading ? (
              <div className="loading-wrapper" style={{ padding: "6rem 0" }}>
                <div className="spinner" style={{ width: "48px", height: "48px", borderTopColor: "var(--accent-indigo)" }}></div>
                <h3 className="font-display" style={{ marginTop: "1rem", fontSize: "1.1rem" }}>Executing Neural Networks...</h3>
                <p style={{ color: "var(--text-muted)", fontSize: "0.85rem", maxWidth: "340px", textAlign: "center" }}>
                  STANDARD Preprocessing & CLAHE contrast adjustments are running in parallel.
                </p>
              </div>
            ) : predictions ? (
              <div className="results-grid">
                
                {/* 1. ResNet18 */}
                <div className="model-result-card">
                  <span className="model-name-badge">{MODEL_METADATA.resnet18.name}</span>
                  <div>
                    {predictions.resnet18.confidence > thresholds.resnet18 ? (
                      <span className="prediction-status-badge status-pneumonia">
                        <svg style={{ width: "12px", height: "12px" }} viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="3">
                          <path d="M10.29 3.86L1.82 18a2 2 0 0 0 1.71 3h16.94a2 2 0 0 0 1.71-3L13.71 3.86a2 2 0 0 0-3.42 0z" />
                          <line x1="12" y1="9" x2="12" y2="13" />
                          <line x1="12" y1="17" x2="12.01" y2="17" />
                        </svg>
                        Pneumonia
                      </span>
                    ) : (
                      <span className="prediction-status-badge status-normal">
                        <svg style={{ width: "12px", height: "12px" }} viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="3">
                          <polyline points="20 6 9 17 4 12" />
                        </svg>
                        Normal
                      </span>
                    )}
                  </div>
                  
                  <div className="meter-wrapper">
                    <div className="meter-header">
                      <span>Confidence</span>
                      <span>{(predictions.resnet18.confidence * 100).toFixed(1)}%</span>
                    </div>
                    <div className="meter-container">
                      <div 
                        className="meter-fill" 
                        style={{ 
                          width: `${predictions.resnet18.confidence * 100}%`,
                          backgroundColor: predictions.resnet18.confidence > thresholds.resnet18 ? "var(--accent-rose)" : "var(--accent-emerald)"
                        }}
                      ></div>
                      <div className="meter-marker" style={{ left: `${thresholds.resnet18 * 100}%` }}></div>
                      <span className="meter-marker-label" style={{ left: `${thresholds.resnet18 * 100}%` }}>T</span>
                    </div>
                  </div>
                </div>

                {/* 2. CapsNet */}
                <div className="model-result-card">
                  <span className="model-name-badge">{MODEL_METADATA.capsnet.name}</span>
                  <div>
                    {predictions.capsnet.confidence > thresholds.capsnet ? (
                      <span className="prediction-status-badge status-pneumonia">
                        <svg style={{ width: "12px", height: "12px" }} viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="3">
                          <path d="M10.29 3.86L1.82 18a2 2 0 0 0 1.71 3h16.94a2 2 0 0 0 1.71-3L13.71 3.86a2 2 0 0 0-3.42 0z" />
                          <line x1="12" y1="9" x2="12" y2="13" />
                          <line x1="12" y1="17" x2="12.01" y2="17" />
                        </svg>
                        Pneumonia
                      </span>
                    ) : (
                      <span className="prediction-status-badge status-normal">
                        <svg style={{ width: "12px", height: "12px" }} viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="3">
                          <polyline points="20 6 9 17 4 12" />
                        </svg>
                        Normal
                      </span>
                    )}
                  </div>
                  
                  <div className="meter-wrapper">
                    <div className="meter-header">
                      <span>Vector Length</span>
                      <span>{(predictions.capsnet.confidence).toFixed(3)}</span>
                    </div>
                    <div className="meter-container">
                      <div 
                        className="meter-fill" 
                        style={{ 
                          width: `${predictions.capsnet.confidence * 100}%`,
                          backgroundColor: predictions.capsnet.confidence > thresholds.capsnet ? "var(--accent-rose)" : "var(--accent-emerald)"
                        }}
                      ></div>
                      <div className="meter-marker" style={{ left: `${thresholds.capsnet * 100}%` }}></div>
                      <span className="meter-marker-label" style={{ left: `${thresholds.capsnet * 100}%` }}>T</span>
                    </div>
                  </div>
                </div>

                {/* 3. ResCapsNet */}
                <div className="model-result-card highlight">
                  <span className="model-name-badge" style={{ color: "var(--accent-blue)" }}>{MODEL_METADATA.rescapsnet.name}</span>
                  <div>
                    {predictions.rescapsnet.confidence > thresholds.rescapsnet ? (
                      <span className="prediction-status-badge status-pneumonia">
                        <svg style={{ width: "12px", height: "12px" }} viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="3">
                          <path d="M10.29 3.86L1.82 18a2 2 0 0 0 1.71 3h16.94a2 2 0 0 0 1.71-3L13.71 3.86a2 2 0 0 0-3.42 0z" />
                          <line x1="12" y1="9" x2="12" y2="13" />
                          <line x1="12" y1="17" x2="12.01" y2="17" />
                        </svg>
                        Pneumonia
                      </span>
                    ) : (
                      <span className="prediction-status-badge status-normal">
                        <svg style={{ width: "12px", height: "12px" }} viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="3">
                          <polyline points="20 6 9 17 4 12" />
                        </svg>
                        Normal
                      </span>
                    )}
                  </div>
                  
                  <div className="meter-wrapper">
                    <div className="meter-header">
                      <span>Vector Length</span>
                      <span>{(predictions.rescapsnet.confidence).toFixed(3)}</span>
                    </div>
                    <div className="meter-container">
                      <div 
                        className="meter-fill" 
                        style={{ 
                          width: `${predictions.rescapsnet.confidence * 100}%`,
                          backgroundColor: predictions.rescapsnet.confidence > thresholds.rescapsnet ? "var(--accent-rose)" : "var(--accent-emerald)"
                        }}
                      ></div>
                      <div className="meter-marker" style={{ left: `${thresholds.rescapsnet * 100}%` }}></div>
                      <span className="meter-marker-label" style={{ left: `${thresholds.rescapsnet * 100}%` }}>T</span>
                    </div>
                  </div>
                </div>

              </div>
            ) : (
              <div style={{ textAlign: "center", padding: "4rem 1.5rem", color: "var(--text-muted)", fontSize: "0.95rem" }}>
                <svg style={{ width: "40px", height: "40px", marginBottom: "0.75rem" }} viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.5">
                  <line x1="4" y1="21" x2="4" y2="14" />
                  <line x1="4" y1="10" x2="4" y2="3" />
                  <line x1="12" y1="21" x2="12" y2="12" />
                  <line x1="12" y1="8" x2="12" y2="3" />
                  <line x1="20" y1="21" x2="20" y2="16" />
                  <line x1="20" y1="12" x2="20" y2="3" />
                  <line x1="1" y1="14" x2="7" y2="14" />
                  <line x1="9" y1="8" x2="15" y2="8" />
                  <line x1="17" y1="16" x2="23" y2="16" />
                </svg>
                <p>Run analysis on a chest X-Ray to view model outputs and decision values.</p>
              </div>
            )}
          </div>

        </div>
      </div>

      {/* Model Metadata Section */}
      <section className="metadata-grid">
        {Object.keys(MODEL_METADATA).map((modelKey) => {
          const meta = MODEL_METADATA[modelKey];
          return (
            <div key={modelKey} className="glass-card metadata-card">
              <h3 className="metadata-label">{meta.name}</h3>
              <p className="metadata-desc">{meta.description}</p>
              <div className="metrics-list">
                <p className="section-label" style={{ fontSize: "0.75rem", marginBottom: "0.25rem", color: "var(--text-muted)" }}>Research Evaluation Metrics</p>
                <div className="metric-row">
                  <span className="metric-name">ROC AUC Score</span>
                  <span className="metric-val">{meta.auc.toFixed(4)}</span>
                </div>
                <div className="metric-row">
                  <span className="metric-name">Sensitivity (Recall)</span>
                  <span className="metric-val">{(meta.sensitivity * 100).toFixed(1)}%</span>
                </div>
                <div className="metric-row">
                  <span className="metric-name">Specificity</span>
                  <span className="metric-val">{(meta.specificity * 100).toFixed(1)}%</span>
                </div>
                <div className="metric-row">
                  <span className="metric-name">Optimal Threshold</span>
                  <span className="metric-val">{meta.threshold.toFixed(4)}</span>
                </div>
              </div>
            </div>
          );
        })}
      </section>
    </div>
  );
}

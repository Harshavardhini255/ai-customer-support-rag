import { useRef, useState } from "react";
import { FileTextIcon, MenuIcon, UploadIcon } from "./Icons.jsx";

export default function KnowledgeBaseView({
  ingestedDocs,
  onUploadPdf,
  isUploading,
  uploadStatus,
  uploadError,
  onToggleNav,
}) {
  const [selectedFile, setSelectedFile] = useState(null);
  const [localError, setLocalError] = useState("");
  const fileInputRef = useRef(null);

  function handleFileChange(event) {
    const file = event.target.files?.[0] || null;
    setLocalError("");
    if (file && !file.name.toLowerCase().endsWith(".pdf")) {
      setLocalError("Only PDF files (.pdf) are supported.");
      setSelectedFile(null);
      return;
    }
    setSelectedFile(file);
  }

  async function handleSubmit(event) {
    event.preventDefault();
    if (!selectedFile || isUploading) return;
    const ok = await onUploadPdf(selectedFile);
    if (ok) {
      setSelectedFile(null);
      if (fileInputRef.current) {
        fileInputRef.current.value = "";
      }
    }
  }

  return (
    <div className="page-view">
      <header className="pane-header">
        <div className="pane-header__left">
          <button
            type="button"
            className="icon-btn mobile-only"
            onClick={onToggleNav}
            aria-label="Open navigation"
          >
            <MenuIcon />
          </button>
          <h1 className="pane-title">Knowledge Base</h1>
        </div>
        <span className="meta-pill">Vector Store: ChromaDB</span>
      </header>

      <div className="page-content">
        <section className="section-block">
          <div className="section-block__head">
            <h2>Ingest Support Document</h2>
            <p>
              Upload a PDF policy or manual. Mira Support extracts text, splits it
              into overlapping chunks, and indexes embeddings into local ChromaDB.
            </p>
          </div>

          <form onSubmit={handleSubmit} className="upload-bar">
            <label className="upload-bar__picker">
              <input
                ref={fileInputRef}
                type="file"
                accept=".pdf,application/pdf"
                onChange={handleFileChange}
                disabled={isUploading}
              />
              <UploadIcon className="icon icon--sm" />
              <span>
                {selectedFile ? selectedFile.name : "Select a .pdf file to upload"}
              </span>
            </label>
            <button
              type="submit"
              className="btn-primary"
              disabled={!selectedFile || isUploading}
            >
              {isUploading ? "Ingesting..." : "Ingest PDF"}
            </button>
          </form>

          {(localError || uploadError) && (
            <div className="feedback feedback--error" role="alert">
              {localError || uploadError}
            </div>
          )}

          {uploadStatus && (
            <div className="feedback feedback--success" role="status">
              Successfully ingested <strong>{uploadStatus.filename}</strong> (
              {uploadStatus.total_chunks} chunk
              {uploadStatus.total_chunks === 1 ? "" : "s"}).
            </div>
          )}
        </section>

        <section className="section-block">
          <div className="section-block__head">
            <h2>Session Documents</h2>
            <p>
              Documents uploaded during this browser session. Re-uploading a file
              with the same name replaces its previous chunks in ChromaDB.
            </p>
          </div>

          {ingestedDocs.length === 0 ? (
            <div className="table-empty">
              No documents uploaded in this session yet. Upload a PDF above (for
              example, <code>sample_docs/return_policy.pdf</code>).
            </div>
          ) : (
            <div className="table-wrap">
              <table className="data-table">
                <thead>
                  <tr>
                    <th>Document</th>
                    <th>Chunks</th>
                    <th>Status</th>
                    <th>Ingested</th>
                  </tr>
                </thead>
                <tbody>
                  {ingestedDocs.map((doc) => (
                    <tr key={doc.filename}>
                      <td>
                        <span className="table-file">
                          <FileTextIcon className="icon icon--xs" />
                          <span>{doc.filename}</span>
                        </span>
                      </td>
                      <td className="tabular">{doc.total_chunks}</td>
                      <td>
                        <span className="state-pill state-pill--online">
                          {doc.status}
                        </span>
                      </td>
                      <td className="tabular">{doc.ingestedAt || "Just now"}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          )}
        </section>
      </div>
    </div>
  );
}

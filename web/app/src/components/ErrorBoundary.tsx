import { Component } from "react";
import type { ErrorInfo, ReactNode } from "react";

/** Last line of defence: a rendering bug shows a plain message and a way back instead of a blank page. */
export class ErrorBoundary extends Component<{ children: ReactNode }, { failed: boolean }> {
  state = { failed: false };

  static getDerivedStateFromError(): { failed: boolean } {
    return { failed: true };
  }

  componentDidCatch(error: Error, info: ErrorInfo): void {
    console.error("RepurposeMap rendering error", error, info.componentStack);
  }

  render(): ReactNode {
    if (!this.state.failed) return this.props.children;
    return (
      <div className="crash" role="alert">
        <h1>Something went wrong on this page.</h1>
        <p>Nothing you did caused this, and no data was lost. Reload to try again.</p>
        <p>
          <button type="button" className="button button-primary" onClick={() => window.location.reload()}>
            Reload
          </button>{" "}
          <a href="#/home" onClick={() => window.location.reload()}>
            Go to the home page
          </a>
        </p>
      </div>
    );
  }
}

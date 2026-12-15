import { useEffect } from "react";
import { useTelemetryStore } from "@/store/telemetry";

// Cap at 8s so a flapping server doesn't get hammered.
const BACKOFF_MS = [500, 1000, 2000, 4000, 8000];

export function useTelemetryWs(robotId: string) {
  const update = useTelemetryStore((s) => s.update);
  const setWsStatus = useTelemetryStore((s) => s.setWsStatus);

  useEffect(() => {
    if (!robotId.trim()) return;
    let closed = false;
    let ws: WebSocket | null = null;
    let timer: ReturnType<typeof setTimeout> | null = null;
    let attempt = 0;

    const connect = () => {
      if (closed) return;
      setWsStatus(robotId, attempt === 0 ? "connecting" : "reconnecting");
      const protocol = window.location.protocol === "https:" ? "wss:" : "ws:";
      const url = `${protocol}//${window.location.host}/ws/telemetry/${encodeURIComponent(robotId)}`;
      const socket = new WebSocket(url);
      ws = socket;

      socket.onopen = () => {
        if (closed) return;
        attempt = 0;
        setWsStatus(robotId, "connected");
      };

      socket.onmessage = (event) => {
        if (closed || ws !== socket) return;
        try {
          update(JSON.parse(event.data));
        } catch {
          // Junk frame — skip it, don't kill the socket.
        }
      };

      socket.onclose = () => {
        if (closed) return;
        ws = null;
        setWsStatus(robotId, "reconnecting");
        const delay = BACKOFF_MS[Math.min(attempt, BACKOFF_MS.length - 1)];
        attempt += 1;
        timer = setTimeout(connect, delay);
      };
    };

    connect();

    return () => {
      closed = true;
      if (timer) clearTimeout(timer);
      ws?.close();
      setWsStatus(robotId, "disconnected");
    };
  }, [robotId, setWsStatus, update]);
}

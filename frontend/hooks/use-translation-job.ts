"use client";

import { useEffect, useState } from "react";
import {
  cancelJob,
  JobEvent,
  Provider,
  startTranslateJob,
  Style,
  subscribeProgress,
} from "@/lib/api-client";

export function useTranslationJob() {
  const [jobId, setJobId] = useState<string | null>(null);
  const [events, setEvents] = useState<JobEvent[]>([]);
  const [images, setImages] = useState<string[]>([]);
  const [progress, setProgress] = useState(0);
  const [running, setRunning] = useState(false);
  const [error, setError] = useState<string | null>(null);

  async function start(input: { folder_path: string; provider: Provider; style: Style }) {
    setEvents([]);
    setImages([]);
    setProgress(0);
    setError(null);
    setRunning(true);

    try {
      const response = await startTranslateJob(input);
      setJobId(response.job_id);
    } catch (exc) {
      setError(exc instanceof Error ? exc.message : String(exc));
      setRunning(false);
    }
  }

  async function cancel() {
    if (!jobId) return;
    await cancelJob(jobId);
  }

  useEffect(() => {
    if (!jobId) return;

    return subscribeProgress(
      jobId,
      (event) => {
        setEvents((current) => [...current, event]);
        setProgress(event.progress);

        if (event.image_path) {
          setImages((current) => [...current, event.image_path as string]);
        }

        if (event.type === "completed" || event.type === "cancelled" || event.type === "failed") {
          setRunning(false);
        }

        if (event.type === "failed") {
          setError(event.message);
        }
      },
      () => {
        setError("Mất kết nối WebSocket progress");
        setRunning(false);
      },
    );
  }, [jobId]);

  return {
    jobId,
    events,
    images,
    progress,
    running,
    error,
    start,
    cancel,
  };
}

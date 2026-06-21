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
    setJobId(null);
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
    try {
      await cancelJob(jobId);
    } catch (exc) {
      setError(exc instanceof Error ? exc.message : String(exc));
      setRunning(false);
    }
  }

  useEffect(() => {
    if (!jobId) return;

    return subscribeProgress(
      jobId,
      (event) => {
        setEvents((current) => [...current, event]);
        setProgress(event.progress);

        if (event.image_path) {
          const path = event.image_path;
          setImages((current) => [...current, path]);
        }

        if (event.type === "completed" || event.type === "cancelled" || event.type === "failed") {
          setRunning(false);
        }

        if (event.type === "failed") {
          setError(event.message);
        }
      },
      (error) => {
        setError(error instanceof Error ? error.message : String(error));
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

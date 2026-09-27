"use client";

import { useSyncExternalStore } from "react";

let artworkHidden = false;
const listeners = new Set<() => void>();

function subscribe(listener: () => void) {
  listeners.add(listener);
  return () => { listeners.delete(listener); };
}

function currentState() {
  return artworkHidden;
}

function serverState() {
  return false;
}

export function setArtworkHidden(hidden: boolean) {
  if (artworkHidden === hidden) return;
  artworkHidden = hidden;
  listeners.forEach((listener) => listener());
}

export function toggleArtworkHidden() {
  setArtworkHidden(!artworkHidden);
}

export function useArtworkHidden() {
  return useSyncExternalStore(subscribe, currentState, serverState);
}

import { contextBridge, ipcRenderer } from "electron";

contextBridge.exposeInMainWorld("skydiveAPI", {
  getConfig: () => ipcRenderer.invoke("get-config"),
  getAppInfo: () => ipcRenderer.invoke("get-app-info"),
  getStartupStatus: () => ipcRenderer.invoke("get-startup-status"),
  getUpdateStatus: () => ipcRenderer.invoke("get-update-status"),
  checkForUpdates: () => ipcRenderer.invoke("check-for-updates"),
  downloadUpdate: () => ipcRenderer.invoke("download-update"),
  installUpdate: () => ipcRenderer.invoke("install-update"),
  onEmergencyStop: (callback: () => void) => {
    const handler = () => callback();
    ipcRenderer.on("emergency-stop-triggered", handler);
    return () => ipcRenderer.removeListener("emergency-stop-triggered", handler);
  },
  onStartupStatus: (callback: (status: unknown) => void) => {
    const handler = (_event: unknown, status: unknown) => callback(status);
    ipcRenderer.on("startup-status", handler);
    return () => ipcRenderer.removeListener("startup-status", handler);
  },
  onUpdateStatus: (callback: (status: unknown) => void) => {
    const handler = (_event: unknown, status: unknown) => callback(status);
    ipcRenderer.on("update-status", handler);
    return () => ipcRenderer.removeListener("update-status", handler);
  },
});

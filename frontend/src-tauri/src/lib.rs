use std::sync::Mutex;

use tauri::Manager;
use tauri_plugin_shell::process::{CommandChild, CommandEvent};
use tauri_plugin_shell::ShellExt;

#[cfg_attr(mobile, tauri::mobile_entry_point)]
pub fn run() {
  let app = tauri::Builder::default()
    .plugin(tauri_plugin_dialog::init())
    .plugin(tauri_plugin_shell::init())
    .setup(|app| {
      let data_dir = app.path().app_data_dir()?;
      std::fs::create_dir_all(&data_dir)?;
      app.handle().plugin(
        tauri_plugin_log::Builder::new()
          .targets([tauri_plugin_log::Target::new(
            tauri_plugin_log::TargetKind::Folder {
              path: data_dir.clone(),
              file_name: Some("app".to_string()),
            },
          )])
          .level(log::LevelFilter::Info)
          .build(),
      )?;
      let sidecar = app
        .shell()
        .sidecar("manga-backend")?
        .env(
          "MANGA_TRANSLATOR_DATA_DIR",
          data_dir.to_string_lossy().to_string(),
        );
      let (mut rx, child) = sidecar.spawn()?;
      let app_handle = app.handle().clone();
      app
        .handle()
        .manage(Mutex::<Option<CommandChild>>::new(Some(child)));
      tauri::async_runtime::spawn(async move {
        while let Some(event) = rx.recv().await {
          match event {
            CommandEvent::Stdout(line) => {
              log::info!("sidecar stdout: {}", String::from_utf8_lossy(&line).trim_end());
            }
            CommandEvent::Stderr(line) => {
              log::error!("sidecar stderr: {}", String::from_utf8_lossy(&line).trim_end());
            }
            CommandEvent::Error(msg) => {
              log::error!("sidecar error: {msg}");
            }
            CommandEvent::Terminated(payload) => {
              log::info!(
                "sidecar terminated: code={:?} signal={:?}",
                payload.code,
                payload.signal
              );
              take_sidecar(&app_handle);
            }
            _ => log::warn!("sidecar: unhandled command event"),
          }
        }
      });
      Ok(())
    })
    .build(tauri::generate_context!());

  let app = match app {
    Ok(app) => app,
    Err(e) => {
      log::error!("failed to build tauri application: {e}");
      std::process::exit(1);
    }
  };

  app.run(|app_handle, event| match event {
    tauri::RunEvent::Exit => kill_sidecar(app_handle),
    tauri::RunEvent::ExitRequested { .. } => {},
    _ => {},
  });
}

fn kill_sidecar(app_handle: &tauri::AppHandle) {
  if let Some(child) = take_sidecar(app_handle) {
    if let Err(e) = child.kill() {
      log::error!("failed to kill sidecar: {e}");
    }
  }
}

fn take_sidecar(app_handle: &tauri::AppHandle) -> Option<CommandChild> {
  let state = app_handle.try_state::<Mutex<Option<CommandChild>>>()?;
  let child = match state.lock() {
    Ok(mut guard) => guard.take(),
    Err(poisoned) => {
      log::error!("sidecar state lock poisoned during shutdown");
      poisoned.into_inner().take()
    }
  };
  child
}

#[cfg_attr(mobile, tauri::mobile_entry_point)]
pub fn run() {
  tauri::Builder::default()
    .plugin(tauri_plugin_dialog::init())
    .plugin(tauri_plugin_shell::init())
    .setup(|app| {
      use tauri::Manager;
      use tauri_plugin_shell::ShellExt;
      if cfg!(debug_assertions) {
        app.handle().plugin(
          tauri_plugin_log::Builder::default()
            .level(log::LevelFilter::Info)
            .build(),
        )?;
      }
      let data_dir = app.path().app_data_dir()?;
      std::fs::create_dir_all(&data_dir)?;
      let sidecar = app
        .shell()
        .sidecar("manga-backend")?
        .env("MANGA_TRANSLATOR_DATA_DIR", data_dir.to_string_lossy().to_string());
      let (_rx, _child) = sidecar.spawn()?;
      Ok(())
    })
    .run(tauri::generate_context!())
    .expect("error while running tauri application");
}

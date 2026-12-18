fn main() {
    #[cfg(windows)]
    {
        if std::env::var_os("CARGO_CFG_WINDOWS").is_some() {
            let icon = "../icon/app_icon.ico";
            println!("cargo:rerun-if-changed={icon}");
            let mut res = winresource::WindowsResource::new();
            res.set_icon(icon);
            res.compile().expect("failed to compile Windows icon resource");
        }
    }
}

//! The app delegate, which owns the menu bar item and its menu.

#[cfg(test)]
mod tests;

use std::cell::{Cell, OnceCell, RefCell};

use objc2::rc::Retained;
use objc2::runtime::{AnyObject, ProtocolObject};
use objc2::{
    DefinedClass, MainThreadMarker, MainThreadOnly, available, define_class, msg_send, sel,
};
use objc2_app_kit::{
    NSApplicationDelegate, NSColor, NSControlTextEditingDelegate, NSMenu, NSMenuDelegate,
    NSMenuItem, NSStatusBar, NSStatusItem, NSTextFieldDelegate, NSVariableStatusItemLength,
};
use objc2_foundation::{
    NSNotification, NSObject, NSObjectProtocol, NSRunLoop, NSRunLoopCommonModes, NSString, NSTimer,
    ns_string,
};
use tracing::{info, warn};

use super::icons;
use super::models::{self, Model};
use super::port::{self, PortField};
use super::server::{Control, State};

/// Seconds between two looks at the server process.
const POLL: f64 = 0.5;

/// State stored on the delegate object.
#[derive(Debug)]
pub struct Ivars {
    /// The menu bar item; it vanishes from the menu bar when dropped.
    status_item: OnceCell<Retained<NSStatusItem>>,
    /// The menu rows of `models::AVAILABLE`, in the same order.
    model_items: OnceCell<Vec<Retained<NSMenuItem>>>,
    /// The server; its model indices are those of `models::AVAILABLE`.
    server: RefCell<Control>,
    /// The text field for the port.
    port_field: OnceCell<Retained<PortField>>,
    /// The port the server should listen on when a model is started.
    port: Cell<u16>,
}

impl Ivars {
    /// No UI yet, and the default port.
    fn new(server: Control) -> Self {
        Self {
            status_item: OnceCell::new(),
            model_items: OnceCell::new(),
            server: RefCell::new(server),
            port_field: OnceCell::new(),
            port: Cell::new(port::DEFAULT),
        }
    }
}

define_class!(
    // SAFETY: NSObject has no subclassing requirements, and `AppDelegate` has no `Drop`.
    /// Receives AppKit's application callbacks and the menu's actions.
    #[unsafe(super(NSObject))]
    #[thread_kind = MainThreadOnly]
    #[name = "SaltAppDelegate"]
    #[ivars = Ivars]
    pub struct AppDelegate;

    // SAFETY: NSObjectProtocol has no safety requirements.
    unsafe impl NSObjectProtocol for AppDelegate {}

    // SAFETY: the method signature matches the protocol's.
    unsafe impl NSApplicationDelegate for AppDelegate {
        /// Creates the menu bar item once AppKit is ready.
        #[unsafe(method(applicationDidFinishLaunching:))]
        fn did_finish_launching(&self, _notification: &NSNotification) {
            self.setup_status_item();
            self.watch_server();
        }

        /// Stops the server when the app quits, which drops nothing by itself.
        #[unsafe(method(applicationWillTerminate:))]
        fn will_terminate(&self, _notification: &NSNotification) {
            self.ivars().server.borrow_mut().stop();
        }
    }

    // SAFETY: the method signature matches the protocol's.
    unsafe impl NSControlTextEditingDelegate for AppDelegate {
        /// Takes over the port on every key press.
        #[unsafe(method(controlTextDidChange:))]
        fn control_text_did_change(&self, _notification: &NSNotification) {
            if let Some(field) = self.ivars().port_field.get() {
                self.ivars().port.set(field.read());
            }
        }
    }

    // SAFETY: the protocol has no required methods.
    unsafe impl NSTextFieldDelegate for AppDelegate {}

    // SAFETY: the method signature matches the protocol's.
    unsafe impl NSMenuDelegate for AppDelegate {
        /// Shows the port in effect, which is the default if the field was left empty.
        #[unsafe(method(menuDidClose:))]
        fn menu_did_close(&self, _menu: &NSMenu) {
            if let Some(field) = self.ivars().port_field.get() {
                field.show(self.ivars().port.get());
            }
        }
    }

    /// Actions of the menu and the timer.
    impl AppDelegate {
        /// Closes the menu and starts the server for the clicked model, or stops it.
        #[unsafe(method(toggleModel:))]
        fn toggle_model(&self, sender: &NSMenuItem) {
            // AppKit should have closed the menu by now, but it was seen staying open.
            // SAFETY: the menu is alive, as it holds the clicked item.
            if let Some(menu) = unsafe { sender.menu() } {
                menu.cancelTracking();
            }

            let Some((index, model)) = usize::try_from(sender.tag())
                .ok()
                .and_then(|index| Some((index, models::AVAILABLE.get(index)?)))
            else {
                warn!(tag = sender.tag(), "the clicked menu item is no model");
                return;
            };
            let ivars = self.ivars();
            ivars
                .server
                .borrow_mut()
                .toggle(index, model.repo, ivars.port.get());
            self.show_state();
        }

        /// Shows what has become of the server since the last look.
        #[unsafe(method(pollServer:))]
        fn poll_server(&self, _timer: &NSTimer) {
            let changed = self.ivars().server.borrow_mut().poll();
            if changed {
                self.show_state();
            }
        }
    }
);

impl AppDelegate {
    /// Creates the delegate for `server`, without any UI yet.
    pub fn new(mtm: MainThreadMarker, server: Control) -> Retained<Self> {
        let this = Self::alloc(mtm).set_ivars(Ivars::new(server));
        // SAFETY: `init` is NSObject's designated initializer.
        unsafe { msg_send![super(this), init] }
    }

    /// Puts the icon in the menu bar, with the model list as its dropdown menu.
    fn setup_status_item(&self) {
        let item = NSStatusBar::systemStatusBar().statusItemWithLength(NSVariableStatusItemLength);
        let model_items: Vec<_> = (0..models::AVAILABLE.len())
            .map(|index| self.model_item(index))
            .collect();

        let (port_row, port_field) = port::row(self.mtm());
        // SAFETY: `self` lives as long as the app, so the weak reference stays valid.
        unsafe { port_field.setDelegate(Some(ProtocolObject::from_ref(self))) };
        let port_item = NSMenuItem::new(self.mtm());
        port_item.setView(Some(&port_row));

        let menu = build_menu(self.mtm(), &model_items, &port_item);
        menu.setDelegate(Some(ProtocolObject::from_ref(self)));
        item.setMenu(Some(&menu));

        let ivars = self.ivars();
        if ivars.status_item.set(item).is_err()
            || ivars.model_items.set(model_items).is_err()
            || ivars.port_field.set(port_field).is_err()
        {
            warn!("the menu bar item was already set up");
            return;
        }
        self.show_state();
        info!("menu bar item ready");
    }

    /// Looks at the server regularly, also while the menu is open.
    fn watch_server(&self) {
        let target: &AnyObject = self;
        // SAFETY: `self` implements `pollServer:`, which takes the timer that sends it.
        let timer = unsafe {
            NSTimer::timerWithTimeInterval_target_selector_userInfo_repeats(
                POLL,
                target,
                sel!(pollServer:),
                None,
                true,
            )
        };
        // SAFETY: the mode is a constant of Foundation, and this is the main thread's loop.
        unsafe { NSRunLoop::currentRunLoop().addTimer_forMode(&timer, NSRunLoopCommonModes) };
    }

    /// Builds a model's row; `show_state` fills in its text and logo.
    ///
    /// `index` is the model's position in `models::AVAILABLE`.
    fn model_item(&self, index: usize) -> Retained<NSMenuItem> {
        let item = NSMenuItem::new(self.mtm());
        item.setTag(index as isize);
        let target: &AnyObject = self;
        // SAFETY: `self` implements `toggleModel:`, which takes the menu item that sends
        // it, and lives as long as the app.
        unsafe {
            item.setTarget(Some(target));
            item.setAction(Some(sel!(toggleModel:)));
        }
        item
    }

    /// Shows the state of the server: in the rows of the models, as a badge on the menu
    /// bar item and the model that is on, and by locking the port while one is.
    fn show_state(&self) {
        let ivars = self.ivars();
        let server = ivars.server.borrow();

        if let Some(button) = ivars
            .status_item
            .get()
            .and_then(|item| item.button(self.mtm()))
        {
            let icon = icons::salt(ns_string!("salt"));
            let icon = icon.and_then(|icon| match server.current() {
                State::Starting => icons::with_play_badge(
                    &icon,
                    NSColor::systemOrangeColor(),
                    ns_string!("salt, model starting"),
                ),
                State::Running { .. } => icons::with_play_badge(
                    &icon,
                    NSColor::systemGreenColor(),
                    ns_string!("salt, model on"),
                ),
                State::Off | State::Failed(_) => Some(icon),
            });
            if icon.is_none() {
                warn!("the menu bar icon is missing, showing text instead");
                button.setTitle(ns_string!("salt"));
            }
            button.setImage(icon.as_deref());
        } else {
            warn!("the menu bar item has no button, so it shows no icon");
        }

        let items = ivars.model_items.get().into_iter().flatten();
        for (index, (item, model)) in items.zip(models::AVAILABLE).enumerate() {
            show_model(item, model, server.state(index));
        }

        // The port can't change under a running model.
        if let Some(field) = ivars.port_field.get() {
            field.setEnabled(!server.current().is_on());
        }
    }
}

/// Fills a model's two-line row: its name, and its size and state below the name.
fn show_model(item: &NSMenuItem, model: &Model, state: &State) {
    let subtitle = model.subtitle(state);
    if available!(macos = 14.4) {
        item.setTitle(&NSString::from_str(model.name()));
        item.setSubtitle(Some(&NSString::from_str(&subtitle)));
    } else {
        // Older versions have no subtitles, and titles of one line.
        item.setTitle(&NSString::from_str(&format!(
            "{} ({})",
            model.name(),
            subtitle.replace('\n', " · ")
        )));
    }

    let logo = icons::logo(model.logo).and_then(|logo| match state {
        State::Starting => {
            icons::with_play_badge(&logo, NSColor::systemOrangeColor(), ns_string!("starting"))
        }
        State::Running { .. } => {
            icons::with_play_badge(&logo, NSColor::systemGreenColor(), ns_string!("on"))
        }
        State::Off | State::Failed(_) => Some(logo),
    });
    if logo.is_none() {
        warn!(model = model.repo, "the model's logo can't be drawn");
    }
    item.setImage(logo.as_deref());
}

/// Builds the dropdown: the rows of the available models, the port, and Quit.
fn build_menu(
    mtm: MainThreadMarker,
    model_items: &[Retained<NSMenuItem>],
    port_item: &NSMenuItem,
) -> Retained<NSMenu> {
    let menu = NSMenu::new(mtm);
    for item in model_items {
        menu.addItem(item);
    }

    menu.addItem(&NSMenuItem::separatorItem(mtm));
    menu.addItem(port_item);
    menu.addItem(&NSMenuItem::separatorItem(mtm));

    // SAFETY: `terminate:` takes one object, as menu actions do; with no target,
    // AppKit routes it to NSApplication, which implements it.
    let quit = unsafe {
        NSMenuItem::initWithTitle_action_keyEquivalent(
            NSMenuItem::alloc(mtm),
            ns_string!("Quit"),
            Some(sel!(terminate:)),
            ns_string!("q"),
        )
    };
    match icons::symbol(ns_string!("power"), None) {
        Some(image) => quit.setImage(Some(&image)),
        None => warn!("the Quit icon is missing"),
    }
    menu.addItem(&quit);
    menu
}

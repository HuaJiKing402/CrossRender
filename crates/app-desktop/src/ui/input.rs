use renderer_core::Renderer;
use winit::{
    dpi::PhysicalPosition,
    event::{ElementState, MouseButton, MouseScrollDelta, WindowEvent},
};

/// 场景输入状态独立于 GUI；GUI 消费事件时不会驱动相机。
#[derive(Default)]
pub struct InputRouter {
    drag_button: Option<MouseButton>,
    last_cursor: Option<PhysicalPosition<f64>>,
}

impl InputRouter {
    pub fn gui_consumed(&mut self) {
        self.drag_button = None;
        self.last_cursor = None;
    }

    pub fn on_window_event(&mut self, event: &WindowEvent, renderer: &mut Renderer) {
        match event {
            WindowEvent::MouseInput { state, button, .. } => match state {
                ElementState::Pressed => {
                    if matches!(
                        button,
                        MouseButton::Left | MouseButton::Right | MouseButton::Middle
                    ) {
                        self.drag_button = Some(*button);
                    }
                }
                ElementState::Released => {
                    if self.drag_button == Some(*button) {
                        self.drag_button = None;
                    }
                }
            },
            WindowEvent::CursorMoved { position, .. } => {
                let previous = self.last_cursor.replace(*position);
                if let (Some(previous), Some(button)) = (previous, self.drag_button) {
                    let dx = (position.x - previous.x) as f32;
                    let dy = (position.y - previous.y) as f32;
                    match button {
                        MouseButton::Left => renderer.orbit(dx, dy),
                        MouseButton::Right | MouseButton::Middle => renderer.pan(dx, dy),
                        _ => {}
                    }
                }
            }
            WindowEvent::MouseWheel { delta, .. } => {
                let lines = match delta {
                    MouseScrollDelta::LineDelta(_, y) => *y,
                    MouseScrollDelta::PixelDelta(position) => position.y as f32 / 50.0,
                };
                if lines != 0.0 {
                    renderer.zoom(lines.clamp(-3.0, 3.0));
                }
            }
            WindowEvent::CursorLeft { .. } | WindowEvent::Focused(false) => self.gui_consumed(),
            _ => {}
        }
    }
}

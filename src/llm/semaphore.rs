use tokio::sync::Semaphore;
use std::sync::OnceLock;

static SEMAPHORE: OnceLock<Semaphore> = OnceLock::new();

pub fn get_semaphore() -> &'static Semaphore {
    SEMAPHORE.get_or_init(|| Semaphore::new(3))
}
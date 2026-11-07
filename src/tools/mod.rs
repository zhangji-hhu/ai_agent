pub mod calculator;
pub mod web_search;

use async_openai::types::chat::ChatCompletionTools;
use calculator::definition::calculator_tool_definition;
use web_search::definition::web_search_tool_definition;

pub fn tools() -> Vec<ChatCompletionTools> {
    vec![calculator_tool_definition(), web_search_tool_definition()]
}
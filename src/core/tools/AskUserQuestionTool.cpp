#include "AskUserQuestionTool.hpp"
#include "ToolNames.hpp"
#include "../power/WakeHold.hpp"
#include "../utils/JsonUtils.hpp"
#include <simdjson.h>
#include <format>
#include <random>
#include <sstream>
#include <unordered_map>

namespace core::tools {

namespace {

/// JSON Schema for one entry of `questions`, mirroring exactly what execute()
/// reads. Declaring it is not cosmetic: Gemini and Cloud Code Assist reject an
/// `array` parameter whose `items` is absent (`INVALID_ARGUMENT: …
/// properties[questions].items: missing field`), which failed every request
/// that offered this tool.
constexpr std::string_view kQuestionItemsSchema = R"({
  "type": "object",
  "properties": {
    "question": {
      "type": "string",
      "description": "The specific, actionable question."
    },
    "id": {
      "type": "string",
      "description": "Optional stable identifier (snake_case); its answer is keyed by it instead of the question text."
    },
    "header": {
      "type": "string",
      "description": "Short category tag (max 12 chars, e.g. 'Auth', 'Style')."
    },
    "body": {
      "type": "string",
      "description": "Optional longer context shown beneath the question."
    },
    "multi_select": {
      "type": "boolean",
      "description": "True when multiple answers are valid."
    },
    "options": {
      "type": "array",
      "description": "2-4 meaningful, distinct choices.",
      "items": {
        "type": "object",
        "properties": {
          "label": {
            "type": "string",
            "description": "Option text shown as a choice."
          },
          "description": {
            "type": "string",
            "description": "Brief explanation of the trade-off."
          }
        },
        "required": ["label"],
        "additionalProperties": false
      }
    }
  },
  "required": ["question", "options"],
  "additionalProperties": false
})";

std::string generateUuid() {
    static std::random_device rd;
    static std::mt19937 gen(rd());
    static std::uniform_int_distribution<> dis(0, 15);
    
    const char* hex = "0123456789abcdef";
    std::string uuid;
    uuid.reserve(36);
    
    for (int i = 0; i < 8; ++i) uuid += hex[dis(gen)];
    uuid += '-';
    for (int i = 0; i < 4; ++i) uuid += hex[dis(gen)];
    uuid += '-';
    for (int i = 0; i < 4; ++i) uuid += hex[dis(gen)];
    uuid += '-';
    for (int i = 0; i < 4; ++i) uuid += hex[dis(gen)];
    uuid += '-';
    for (int i = 0; i < 12; ++i) uuid += hex[dis(gen)];
    
    return uuid;
}

} // namespace

AskUserQuestionTool::AskUserQuestionTool() = default;

ToolDefinition AskUserQuestionTool::get_definition() const {
    ToolDefinition def;
    def.name = std::string(names::kAskUserQuestion);
    def.title = "Question";
    def.description = R"(Ask the user structured question(s) to guide the conversation.

Use this tool when you need user input to make a decision, clarify requirements, or choose between options. The user will see a dialog with your question and the provided options.

Guidelines:
- Ask specific, actionable questions
- Provide 2-4 meaningful, distinct options
- Add brief descriptions to explain trade-offs
- Use multi_select only when multiple answers are valid
- Keep header tags short (max 12 chars, e.g. 'Auth', 'Style'))";

    def.parameters = {
        {
            .name = "questions",
            .type = "array",
            .description = "The questions to ask the user (1-4 questions).",
            .required = true,
            .items_schema = std::string{kQuestionItemsSchema},
        },
    };

    def.annotations = {
        .read_only_hint = true,  // renders a dialog and returns the answer
        .idempotent_hint = true,
    };
    // The dialog opens in Filo. An MCP client's user is elsewhere, so the call would wait for no one.
    def.agent_only = true;

    return def;
}

std::string AskUserQuestionTool::execute(
    const std::string& args_json,
    const core::context::SessionContext& context) {
    if (!questionCallback_) {
        return R"({"error":"AskUserQuestion tool not initialized with a UI callback."})";
    }

    simdjson::dom::parser parser;
    simdjson::dom::element document;
    
    if (parser.parse(args_json).get(document) != simdjson::SUCCESS) {
        return R"({"error":"Failed to parse tool arguments as JSON."})";
    }

    simdjson::dom::array questions_array;
    if (document["questions"].get(questions_array) != simdjson::SUCCESS) {
        return R"({"error":"Missing or invalid 'questions' parameter."})";
    }

    QuestionRequest request;
    request.id = generateUuid();
    request.session_id = context.session_id;
    request.promise = std::make_shared<std::promise<std::optional<std::vector<std::pair<std::string, std::string>>>>>();

    // Answers are keyed by question text; the caller's id replaces it when given.
    std::unordered_map<std::string, std::string> answer_keys;

    for (auto question_elem : questions_array) {
        QuestionItem item;
        
        std::string_view question_text;
        if (question_elem["question"].get(question_text) == simdjson::SUCCESS) {
            item.question = std::string(question_text);
        }
        std::string_view question_id;
        if (question_elem["id"].get(question_id) == simdjson::SUCCESS && !question_id.empty()
            && !item.question.empty()) {
            answer_keys.try_emplace(item.question, question_id);
        }
        
        std::string_view header;
        if (question_elem["header"].get(header) == simdjson::SUCCESS) {
            item.header = std::string(header);
        }
        
        bool multi_select = false;
        if (question_elem["multi_select"].get(multi_select) == simdjson::SUCCESS) {
            item.multi_select = multi_select;
        }
        
        std::string_view body;
        if (question_elem["body"].get(body) == simdjson::SUCCESS) {
            item.body = std::string(body);
        }

        simdjson::dom::array options_array;
        if (question_elem["options"].get(options_array) == simdjson::SUCCESS) {
            for (auto option_elem : options_array) {
                QuestionOption opt;
                
                std::string_view label;
                if (option_elem["label"].get(label) == simdjson::SUCCESS) {
                    opt.label = std::string(label);
                }
                
                std::string_view description;
                if (option_elem["description"].get(description) == simdjson::SUCCESS) {
                    opt.description = std::string(description);
                }
                
                // "Other" is supplied by the tool as one dedicated free-text
                // row. Ignore a duplicate choice from the caller so the UI
                // never renders both a regular label and an input row.
                if (!opt.label.empty() && opt.label != "Other") {
                    item.options.push_back(std::move(opt));
                }
            }
        }

        // Add one synthetic free-text row. "Other" is a UI placeholder, not
        // the label of a regular choice.
        QuestionOption other_opt;
        other_opt.accepts_free_text = true;
        item.options.push_back(std::move(other_opt));

        if (!item.question.empty() && item.options.size() >= 2) {
            request.questions.push_back(std::move(item));
        }
    }

    if (request.questions.empty()) {
        return R"({"error":"No valid questions provided. Each question needs 'question' text and at least 2 'options'."})";
    }

    // Nothing works while the question waits, so the computer may sleep
    // until the user answers.
    auto future = request.promise->get_future();
    std::optional<std::vector<std::pair<std::string, std::string>>> answers;
    {
        const core::power::Waiting waiting;
        // Send the question to the UI
        questionCallback_(request);
        // Wait for the answer
        answers = future.get();
    }

    if (!answers.has_value()) {
        // User dismissed/cancelled
        return R"({"answers": {}, "note": "User dismissed the question without answering."})";
    }

    // Format the answers as JSON
    std::ostringstream json;
    json << "{\"answers\": {";
    bool first = true;
    for (const auto& [question, answer] : *answers) {
        if (!first) json << ", ";
        first = false;
        const auto keyed = answer_keys.find(question);
        const std::string& key = keyed == answer_keys.end() ? question : keyed->second;
        json << "\"" << core::utils::escape_json_string(key) << "\": \""
             << core::utils::escape_json_string(answer) << "\"";
    }
    json << "}}";

    return json.str();
}

void AskUserQuestionTool::setQuestionCallback(std::function<void(QuestionRequest)> callback) {
    questionCallback_ = std::move(callback);
}

} // namespace core::tools

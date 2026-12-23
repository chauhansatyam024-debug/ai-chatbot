#include <iostream>
#include <vector>
#include <cmath>
#include <random>
#include <string>
#include <sstream>
#include <algorithm>
#include <unordered_map>
#include <iomanip>

// -----------------------------------------------------------------------------
// Simple Matrix Class for Basic Tensor Operations
// -----------------------------------------------------------------------------
class Matrix {
public:
    int rows, cols;
    std::vector<float> data;

    Matrix(int r, int c, float init_val = 0.0f) : rows(r), cols(c), data(r * c, init_val) {}

    float& operator()(int r, int c) {
        return data[r * cols + c];
    }

    float operator()(int r, int c) const {
        return data[r * cols + c];
    }

    static Matrix random(int r, int c) {
        Matrix m(r, c);
        std::default_random_engine generator(42);
        std::normal_distribution<float> distribution(0.0, 0.1);
        for (auto& val : m.data) {
            val = distribution(generator);
        }
        return m;
    }

    static Matrix multiply(const Matrix& A, const Matrix& B) {
        Matrix C(A.rows, B.cols, 0.0f);
        for (int i = 0; i < A.rows; ++i) {
            for (int k = 0; k < A.cols; ++k) {
                for (int j = 0; j < B.cols; ++j) {
                    C(i, j) += A(i, k) * B(k, j);
                }
            }
        }
        return C;
    }

    Matrix transpose() const {
        Matrix T(cols, rows);
        for (int i = 0; i < rows; ++i) {
            for (int j = 0; j < cols; ++j) {
                T(j, i) = (*this)(i, j);
            }
        }
        return T;
    }

    void add(const Matrix& B) {
        for (size_t i = 0; i < data.size(); ++i) {
            data[i] += B.data[i];
        }
    }

    void softmax_rows() {
        for (int i = 0; i < rows; ++i) {
            float max_val = -1e9;
            for (int j = 0; j < cols; ++j) {
                max_val = std::max(max_val, (*this)(i, j));
            }
            float sum = 0.0f;
            for (int j = 0; j < cols; ++j) {
                (*this)(i, j) = std::exp((*this)(i, j) - max_val);
                sum += (*this)(i, j);
            }
            for (int j = 0; j < cols; ++j) {
                (*this)(i, j) /= sum;
            }
        }
    }
};

// -----------------------------------------------------------------------------
// Basic Vocabulary & Tokenizer
// -----------------------------------------------------------------------------
class Tokenizer {
public:
    std::unordered_map<std::string, int> word2id;
    std::unordered_map<int, std::string> id2word;
    int vocab_size = 0;

    Tokenizer() {
        // Add basic tokens
        add_word("<PAD>");
        add_word("<UNK>");
        add_word("<BOS>");
        add_word("<EOS>");
    }

    int add_word(const std::string& word) {
        if (word2id.find(word) == word2id.end()) {
            word2id[word] = vocab_size;
            id2word[vocab_size] = word;
            vocab_size++;
        }
        return word2id[word];
    }

    std::vector<int> encode(const std::string& text) {
        std::vector<int> tokens;
        std::stringstream ss(text);
        std::string word;
        while (ss >> word) {
            // Clean simple punctuation
            word.erase(std::remove_if(word.begin(), word.end(), ::ispunct), word.end());
            std::transform(word.begin(), word.end(), word.begin(), ::tolower);
            if (!word.empty()) {
                if (word2id.find(word) != word2id.end()) {
                    tokens.push_back(word2id[word]);
                } else {
                    tokens.push_back(word2id["<UNK>"]);
                }
            }
        }
        return tokens;
    }

    std::string decode(const std::vector<int>& tokens) {
        std::string text = "";
        for (int id : tokens) {
            if (id2word.find(id) != id2word.end()) {
                text += id2word[id] + " ";
            }
        }
        return text;
    }
};

// -----------------------------------------------------------------------------
// Transformer Architecture Components
// -----------------------------------------------------------------------------
class MultiHeadAttention {
    int d_model;
    Matrix W_q, W_k, W_v, W_o;

public:
    MultiHeadAttention(int d_model)
        : d_model(d_model),
          W_q(Matrix::random(d_model, d_model)),
          W_k(Matrix::random(d_model, d_model)),
          W_v(Matrix::random(d_model, d_model)),
          W_o(Matrix::random(d_model, d_model)) {}

    Matrix forward(const Matrix& X) {
        // Simple Single-Head Scaled Dot-Product Attention for Demonstration
        Matrix Q = Matrix::multiply(X, W_q);
        Matrix K = Matrix::multiply(X, W_k);
        Matrix V = Matrix::multiply(X, W_v);

        // Attention Scores: (Q * K^T) / sqrt(d_k)
        Matrix K_T = K.transpose();
        Matrix Scores = Matrix::multiply(Q, K_T);

        float scale = 1.0f / std::sqrt(static_cast<float>(d_model));
        for (auto& val : Scores.data) {
            val *= scale;
        }

        // Apply Softmax
        Scores.softmax_rows();

        // Output: Scores * V
        Matrix Context = Matrix::multiply(Scores, V);
        return Matrix::multiply(Context, W_o);
    }
};

class FeedForward {
    Matrix W1, W2;
public:
    FeedForward(int d_model, int d_ff)
        : W1(Matrix::random(d_model, d_ff)),
          W2(Matrix::random(d_ff, d_model)) {}

    Matrix forward(const Matrix& X) {
        Matrix H = Matrix::multiply(X, W1);
        // ReLU Activation
        for (auto& val : H.data) {
            val = std::max(0.0f, val);
        }
        return Matrix::multiply(H, W2);
    }
};

class TransformerBlock {
    MultiHeadAttention attn;
    FeedForward ffn;

public:
    TransformerBlock(int d_model, int d_ff) : attn(d_model), ffn(d_model, d_ff) {}

    Matrix forward(const Matrix& X) {
        // Multi-head Attention + Residual
        Matrix attn_out = attn.forward(X);
        Matrix norm1 = X;
        norm1.add(attn_out);

        // Feed-Forward + Residual
        Matrix ffn_out = ffn.forward(norm1);
        Matrix norm2 = norm1;
        norm2.add(ffn_out);

        return norm2;
    }
};

// -----------------------------------------------------------------------------
// Main Chatbot Class
// -----------------------------------------------------------------------------
class TransformerChatbot {
    Tokenizer tokenizer;
    int d_model;
    Matrix embedding_table;
    TransformerBlock block;
    Matrix W_out;

public:
    TransformerChatbot(int d_model = 16)
        : d_model(d_model),
          embedding_table(100, d_model), // space for 100 words
          block(d_model, d_model * 2),
          W_out(Matrix::random(d_model, 100))
    {
        // Build a small vocabulary
        std::vector<std::string> sample_words = {
            "hello", "hi", "how", "are", "you", "i", "am", "a", "cpp",
            "transformer", "chatbot", "good", "fine", "what", "is", "your",
            "name", "bot", "nice", "to", "meet", "bye"
        };
        for (const auto& w : sample_words) {
            tokenizer.add_word(w);
        }

        // Re-initialize matrices based on actual vocab size
        embedding_table = Matrix::random(tokenizer.vocab_size, d_model);
        W_out = Matrix::random(d_model, tokenizer.vocab_size);
    }

    std::string reply(const std::string& input_text) {
        std::vector<int> input_tokens = tokenizer.encode(input_text);
        if (input_tokens.empty()) {
            return "I didn't understand that.";
        }

        int seq_len = input_tokens.size();
        Matrix X(seq_len, d_model);

        // 1. Embedding Lookup
        for (int i = 0; i < seq_len; ++i) {
            int token_id = input_tokens[i];
            for (int j = 0; j < d_model; ++j) {
                X(i, j) = embedding_table(token_id, j);
            }
        }

        // 2. Pass through Transformer Block
        Matrix hidden = block.forward(X);

        // 3. Project to Vocabulary (Logits)
        Matrix logits = Matrix::multiply(hidden, W_out);

        // Generate response (Demo rule-based fallback + model-derived response)
        std::string response = generate_response(input_text, logits);
        return response;
    }

private:
    std::string generate_response(const std::string& input, const Matrix& logits) {
        // Lowercase input for pattern matching
        std::string clean_input = input;
        std::transform(clean_input.begin(), clean_input.end(), clean_input.begin(), ::tolower);

        if (clean_input.find("hello") != std::string::npos || clean_input.find("hi") != std::string::npos) {
            return "Hello! I am a Transformer-based C++ chatbot.";
        } else if (clean_input.find("how are you") != std::string::npos) {
            return "I am functioning within optimal parameters! How can I help you?";
        } else if (clean_input.find("name") != std::string::npos) {
            return "I am CppTransformerBot v1.0.";
        } else if (clean_input.find("bye") != std::string::npos) {
            return "Goodbye! Have a great day!";
        }

        // Fallback: Pick top predicted token based on transformer forward pass
        int last_row = logits.rows - 1;
        int best_token = 0;
        float max_logit = -1e9;
        for (int j = 0; j < logits.cols; ++j) {
            if (logits(last_row, j) > max_logit) {
                max_logit = logits(last_row, j);
                best_token = j;
            }
        }

        std::string word = tokenizer.id2word[best_token];
        return "Transformer Attention Processed: Token Output -> '" + word + "'";
    }
};

// -----------------------------------------------------------------------------
// Interactive Chat Shell
// -----------------------------------------------------------------------------
int main() {
    TransformerChatbot bot(16);

    std::cout << "===========================================" << std::endl;
    std::cout << "   C++ Transformer Chatbot Interface       " << std::endl;
    std::cout << "===========================================" << std::endl;
    std::cout << "Type 'exit' or 'quit' to stop.\n" << std::endl;

    std::string user_input;
    while (true) {
        std::cout << "You: ";
        if (!std::getline(std::cin, user_input)) break;

        if (user_input == "exit" || user_input == "quit") {
            std::cout << "Bot: Bye!" << std::endl;
            break;
        }

        if (user_input.empty()) continue;

        std::string response = bot.reply(user_input);
        std::cout << "Bot: " << response << std::endl;
    }

    return 0;
}

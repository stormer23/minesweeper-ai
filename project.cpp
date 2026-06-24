#include <iostream>
#include <vector>
#include <queue>
#include <map>
#include <numeric>
#include <iomanip>
#include <cmath>
#include <random>
#include "httplib.h"
#include "json.hpp"

using json = nlohmann::json;
using namespace std;

// --- UTILITY MATH ---
double nCr(int n, int k) {
    if (k < 0 || k > n) return 0.0;
    if (k == 0 || k == n) return 1.0;
    if (k > n / 2) k = n - k;
    double res = 1.0;
    for (int i = 1; i <= k; i++) res = res * (n - i + 1) / i;
    return res;
}

struct Constraint {
    int target_mines;
    vector<int> frontier_indices;
};

struct Component {
    vector<int> local_frontier;
    vector<Constraint> constraints;
    map<int, double> models_by_mine_count;
    map<int, map<int, double>> mine_freqs_by_mine_count;
};

// --- SOLVER ENGINE ---
class MinesweeperSolver {
private:
    int width, height, total_mines;
    vector<int> board;
    vector<double> probs;

    int get_idx(int x, int y) { return y * width + x; }

    vector<int> get_neighbors(int idx) {
        vector<int> neighbors;
        int x = idx % width;
        int y = idx / width;
        for (int dy = -1; dy <= 1; dy++) {
            for (int dx = -1; dx <= 1; dx++) {
                if (dx == 0 && dy == 0) continue;
                int nx = x + dx, ny = y + dy;
                if (nx >= 0 && nx < width && ny >= 0 && ny < height) {
                    neighbors.push_back(get_idx(nx, ny));
                }
            }
        }
        return neighbors;
    }

    vector<Component> split_into_components() {
        vector<Component> components;
        vector<bool> visited(width * height, false);
        for (int i = 0; i < width * height; i++) {
            if (board[i] >= 0 && board[i] <= 8 && !visited[i]) {
                Component comp;
                queue<int> q;
                q.push(i);
                visited[i] = true;
                while (!q.empty()) {
                    int curr = q.front();
                    q.pop();
                    int target = board[curr];
                    vector<int> hidden_neighbors;
                    for (int n : get_neighbors(curr)) {
                        if (board[n] == -1) {
                            target--;
                        } else if (board[n] == -2) {
                            hidden_neighbors.push_back(n);
                            if (!visited[n]) {
                                comp.local_frontier.push_back(n);
                                visited[n] = true;
                                for (int nn : get_neighbors(n)) {
                                    if (board[nn] >= 0 && board[nn] <= 8 && !visited[nn]) {
                                        visited[nn] = true;
                                        q.push(nn);
                                    }
                                }
                            }
                        }
                    }
                    if (!hidden_neighbors.empty()) {
                        comp.constraints.push_back({target, hidden_neighbors});
                    }
                }
                if (!comp.constraints.empty()) components.push_back(comp);
            }
        }
        return components;
    }

    void solve_component(Component& comp) {
        map<int, int> global_to_local;
        for (size_t i = 0; i < comp.local_frontier.size(); i++) {
            global_to_local[comp.local_frontier[i]] = i;
        }

        vector<int> current_assignment(comp.local_frontier.size(), -1);

        auto is_valid = [&]() -> bool {
            for (const auto& c : comp.constraints) {
                int mines = 0, unassigned = 0;
                for (int global_idx : c.frontier_indices) {
                    int local_idx = global_to_local[global_idx];
                    if (current_assignment[local_idx] == 1) mines++;
                    else if (current_assignment[local_idx] == -1) unassigned++;
                }
                if (mines > c.target_mines) return false;
                if (mines + unassigned < c.target_mines) return false;
            }
            return true;
        };

        auto backtrack = [&](auto& self, int idx) -> void {
            if (idx == comp.local_frontier.size()) {
                if (is_valid()) {
                    int used_mines = 0;
                    for(int val : current_assignment) if(val == 1) used_mines++;
                    comp.models_by_mine_count[used_mines] += 1.0;
                    for (size_t i = 0; i < comp.local_frontier.size(); i++) {
                        if (current_assignment[i] == 1) {
                            comp.mine_freqs_by_mine_count[used_mines][comp.local_frontier[i]] += 1.0;
                        }
                    }
                }
                return;
            }
            current_assignment[idx] = 1;
            if (is_valid()) self(self, idx + 1);
            current_assignment[idx] = 0;
            if (is_valid()) self(self, idx + 1);
            current_assignment[idx] = -1;
        };

        backtrack(backtrack, 0);
    }

    void calculate_global_probabilities(vector<Component>& components) {
        int total_unrevealed = 0;
        int flagged_mines = 0;
        for (int cell : board) {
            if (cell == -2) total_unrevealed++;
            if (cell == -1) flagged_mines++;
        }
        
        int total_mines_left = total_mines - flagged_mines;
        int total_frontier_cells = 0;
        for (const auto& comp : components) {
            total_frontier_cells += comp.local_frontier.size();
        }
        int num_deep_unknown = total_unrevealed - total_frontier_cells;

        double global_total_weight = 0.0;
        map<int, double> global_cell_prob_numerator; 
        double deep_unknown_prob_numerator = 0.0;

        auto combine_universes = [&](auto& self, size_t comp_idx, int current_frontier_mines, double current_weight, vector<int>& selected_mine_counts) -> void {
            if (comp_idx == components.size()) {
                int mines_in_deep = total_mines_left - current_frontier_mines;
                if (mines_in_deep >= 0 && mines_in_deep <= num_deep_unknown) {
                    double combinations_in_deep = nCr(num_deep_unknown, mines_in_deep);
                    double universe_branch_weight = current_weight * combinations_in_deep;
                    global_total_weight += universe_branch_weight;

                    if (num_deep_unknown > 0) {
                        deep_unknown_prob_numerator += universe_branch_weight * ((double)mines_in_deep / num_deep_unknown);
                    }
                    for (size_t i = 0; i < components.size(); i++) {
                        int m_selected = selected_mine_counts[i];
                        for (int global_idx : components[i].local_frontier) {
                            double expected_mines_in_comp = components[i].mine_freqs_by_mine_count[m_selected][global_idx] / components[i].models_by_mine_count[m_selected];
                            global_cell_prob_numerator[global_idx] += universe_branch_weight * expected_mines_in_comp;
                        }
                    }
                }
                return;
            }
            for (auto const& [m, count] : components[comp_idx].models_by_mine_count) {
                selected_mine_counts.push_back(m);
                self(self, comp_idx + 1, current_frontier_mines + m, current_weight * count, selected_mine_counts);
                selected_mine_counts.pop_back(); 
            }
        };

        vector<int> current_selection;
        combine_universes(combine_universes, 0, 0, 1.0, current_selection);

        if (num_deep_unknown > 0 && global_total_weight > 0) {
            double deep_prob = (deep_unknown_prob_numerator / global_total_weight) * 100.0;
            for (int i = 0; i < width * height; i++) {
                if (board[i] == -2) probs[i] = deep_prob;
            }
        } else {
            for (int i = 0; i < width * height; i++) {
                if (board[i] == -2) probs[i] = 0.0; 
            }
        }

        if (global_total_weight > 0) {
            for (const auto& [global_idx, numerator] : global_cell_prob_numerator) {
                probs[global_idx] = (numerator / global_total_weight) * 100.0;
            }
        }
    }

public:
    MinesweeperSolver(int w, int h, int m) : width(w), height(h), total_mines(m) {
        board.assign(w * h, -2);
        probs.assign(w * h, -1.0);
    }

    void load_state(const vector<int>& new_board) { board = new_board; }

    vector<double> calculate_probabilities() {
        vector<Component> components = split_into_components();
        for (auto& comp : components) solve_component(comp);
        calculate_global_probabilities(components);
        return probs;
    }
};

// --- GAME ENGINE ---
class MinesweeperGame {
public:
    int width, height, total_mines;
    vector<int> real_board; // -1 = mine, 0-8 = counts
    vector<int> visible_board; // -2 = hidden, -1 = flag, 0-8 = revealed, -3 = exploded mine
    bool first_click;
    string state; // "playing", "won", "lost"

    MinesweeperGame(int w = 8, int h = 8, int m = 10) 
        : width(w), height(h), total_mines(m), first_click(true), state("playing") {
        real_board.assign(w * h, 0);
        visible_board.assign(w * h, -2);
    }

    int get_idx(int x, int y) { return y * width + x; }

    vector<int> get_neighbors(int x, int y) {
        vector<int> neighbors;
        for (int dy = -1; dy <= 1; dy++) {
            for (int dx = -1; dx <= 1; dx++) {
                if (dx == 0 && dy == 0) continue;
                int nx = x + dx, ny = y + dy;
                if (nx >= 0 && nx < width && ny >= 0 && ny < height) {
                    neighbors.push_back(get_idx(nx, ny));
                }
            }
        }
        return neighbors;
    }

    void generate_board(int safe_x, int safe_y) {
        mt19937 rng(random_device{}());
        int safe_idx = get_idx(safe_x, safe_y);
        
        // Define safe zone (clicked cell and its immediate neighbors)
        vector<int> safe_zone = get_neighbors(safe_x, safe_y);
        safe_zone.push_back(safe_idx);

        vector<int> available_indices;
        for (int i = 0; i < width * height; i++) {
            bool is_safe = false;
            for(int s : safe_zone) if(i == s) is_safe = true;
            if (!is_safe) available_indices.push_back(i);
        }

        // If too many mines for the safe zone constraint, relax it to just the clicked cell
        if (available_indices.size() < total_mines) {
            available_indices.clear();
            for (int i = 0; i < width * height; i++) {
                if (i != safe_idx) available_indices.push_back(i);
            }
        }

        shuffle(available_indices.begin(), available_indices.end(), rng);
        for (int i = 0; i < total_mines && i < available_indices.size(); i++) {
            real_board[available_indices[i]] = -1; // -1 represents a mine
        }

        // Compute numbers
        for (int y = 0; y < height; y++) {
            for (int x = 0; x < width; x++) {
                int idx = get_idx(x, y);
                if (real_board[idx] == -1) continue;
                int count = 0;
                for (int n : get_neighbors(x, y)) {
                    if (real_board[n] == -1) count++;
                }
                real_board[idx] = count;
            }
        }
    }

    void check_win() {
        if (state == "lost") return;
        int hidden_or_flagged = 0;
        for (int cell : visible_board) {
            if (cell == -2 || cell == -1) hidden_or_flagged++;
        }
        if (hidden_or_flagged == total_mines) {
            state = "won";
            // Auto-flag all remaining
            for (int i = 0; i < width * height; i++) {
                if (visible_board[i] == -2) visible_board[i] = -1;
            }
        }
    }

    void reveal(int x, int y) {
        if (state != "playing") return;
        int idx = get_idx(x, y);
        if (visible_board[idx] != -2) return; // Already revealed or flagged

        if (first_click) {
            generate_board(x, y);
            first_click = false;
        }

        if (real_board[idx] == -1) {
            // Hit a mine
            state = "lost";
            for (int i = 0; i < width * height; i++) {
                if (real_board[i] == -1) visible_board[i] = -3; // -3 represents exploded/revealed mine
            }
            return;
        }

        // Flood fill reveal
        queue<pair<int, int>> q;
        q.push({x, y});
        while (!q.empty()) {
            auto [cx, cy] = q.front();
            q.pop();
            int c_idx = get_idx(cx, cy);

            if (visible_board[c_idx] != -2) continue; // Skip if not hidden
            
            visible_board[c_idx] = real_board[c_idx];

            if (real_board[c_idx] == 0) {
                for (int dy = -1; dy <= 1; dy++) {
                    for (int dx = -1; dx <= 1; dx++) {
                        if (dx == 0 && dy == 0) continue;
                        int nx = cx + dx, ny = cy + dy;
                        if (nx >= 0 && nx < width && ny >= 0 && ny < height) {
                            int n_idx = get_idx(nx, ny);
                            if (visible_board[n_idx] == -2) {
                                q.push({nx, ny});
                            }
                        }
                    }
                }
            }
        }
        check_win();
    }

    void flag(int x, int y) {
        if (state != "playing") return;
        int idx = get_idx(x, y);
        if (visible_board[idx] == -2) {
            visible_board[idx] = -1;
        } else if (visible_board[idx] == -1) {
            visible_board[idx] = -2;
        }
    }
};

MinesweeperGame game;

void set_cors(httplib::Response& res) {
    res.set_header("Access-Control-Allow-Origin", "*");
    res.set_header("Access-Control-Allow-Methods", "POST, GET, OPTIONS");
    res.set_header("Access-Control-Allow-Headers", "Content-Type");
}

int main() {
    httplib::Server svr;

    svr.Options(".*", [](const httplib::Request&, httplib::Response& res) {
        set_cors(res);
    });

    svr.Post("/start", [](const httplib::Request& req, httplib::Response& res) {
        set_cors(res);
        try {
            auto body = json::parse(req.body);
            int w = body.value("width", 8);
            int h = body.value("height", 8);
            int m = body.value("total_mines", 10);
            
            if (w < 5) w = 5; if (w > 30) w = 30;
            if (h < 5) h = 5; if (h > 30) h = 30;
            if (m < 1) m = 1; if (m >= w*h) m = w*h - 1;

            game = MinesweeperGame(w, h, m);

            json response = {
                {"board", game.visible_board},
                {"state", game.state},
                {"width", game.width},
                {"height", game.height},
                {"total_mines", game.total_mines}
            };
            res.set_content(response.dump(), "application/json");
        } catch (...) {
            res.status = 400;
            res.set_content("{\"error\":\"Invalid request\"}", "application/json");
        }
    });

    svr.Post("/click", [](const httplib::Request& req, httplib::Response& res) {
        set_cors(res);
        try {
            auto body = json::parse(req.body);
            int x = body["x"];
            int y = body["y"];
            if (x >= 0 && x < game.width && y >= 0 && y < game.height) {
                game.reveal(x, y);
            }
            json response = {
                {"board", game.visible_board},
                {"state", game.state}
            };
            res.set_content(response.dump(), "application/json");
        } catch (...) {
            res.status = 400;
        }
    });

    svr.Post("/flag", [](const httplib::Request& req, httplib::Response& res) {
        set_cors(res);
        try {
            auto body = json::parse(req.body);
            int x = body["x"];
            int y = body["y"];
            if (x >= 0 && x < game.width && y >= 0 && y < game.height) {
                game.flag(x, y);
            }
            json response = {
                {"board", game.visible_board},
                {"state", game.state}
            };
            res.set_content(response.dump(), "application/json");
        } catch (...) {
            res.status = 400;
        }
    });

    svr.Get("/solve", [](const httplib::Request&, httplib::Response& res) {
        set_cors(res);
        if (game.state != "playing") {
            res.set_content("{}", "application/json");
            return;
        }
        MinesweeperSolver solver(game.width, game.height, game.total_mines);
        solver.load_state(game.visible_board);
        vector<double> probs = solver.calculate_probabilities();
        
        json response = {
            {"probabilities", probs}
        };
        res.set_content(response.dump(), "application/json");
    });

    cout << "Minesweeper Server running on http://localhost:8080\n";
    svr.listen("0.0.0.0", 8080);

    return 0;
}
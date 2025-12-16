#include <iostream>
#include <variant>
#include <vector>
#include <cstdlib>
#include <ctime>
#include "../Core-Foundations/TensorClass/neuroBlock.h"
#include "../Core-Foundations/Activation_Functions/AcFn.h"
#include "loss_fns/Losses.h"
#include "gradients/Gradients.h"
#include <cmath>
#include <map>

using namespace std;

class ANN {
public:
    string ac_fn;
    vector<float> inputs;
    vector<vector<float>> zs_;

    AcFn af;
    Losses lf;
    Gradients gd;
    map<string, variant<string, int, float>> layer_configs;
    vector<map<string, variant<string, int, float>>> h_layers;

    vector<vector<float>> activations_;
    vector<vector<float>> biases;
    vector<vector<float>> weights;
    vector<vector<float>> deltas_;

    void add_input(vector<float> single_line_input) {
        inputs = single_line_input;
    }

    float xavier(int n_in, int n_out) {
        static bool seeded = false;
        if (!seeded) {
            srand(time(0));
            seeded = true;
        }

        float p_limit = sqrt(6.0f / (n_in + n_out));
        float n_limit = -p_limit;
        float weight = n_limit +
                       static_cast<float>(rand()) / static_cast<float>(RAND_MAX) *
                           (p_limit - n_limit);
        return weight;
    }

    float he(int n_in) {
        static bool seeded = false;
        if (!seeded) {
            srand(time(0));
            seeded = true;
        }

        float p_limit = sqrt(6.0f / n_in);
        float n_limit = -p_limit;
        float weight = n_limit +
                       static_cast<float>(rand()) / static_cast<float>(RAND_MAX) *
                           (p_limit - n_limit);
        return weight;
    }

    void build() {
        weights.clear();
        biases.clear();

        for (auto &layer : h_layers) {
            int input_shape = get<int>(layer["input_shape"]);
            int num_neurons = get<int>(layer["num_neurons"]);
            string method = get<string>(layer["weight_init_method"]);

            vector<float> layer_weights;
            for (int i = 0; i < num_neurons * input_shape; i++) {
                layer_weights.push_back(
                    give_weight(method, input_shape, num_neurons));
            }
            weights.push_back(layer_weights);

            vector<float> layer_biases(num_neurons, 0.0f);
            biases.push_back(layer_biases);
        }
    }

    void input_layer(const vector<float> input) {
        inputs = input;
    }

    void add_layer(int input_shape, int num_neurons,
                   string weight_init_method, string ac_fn) {
        layer_configs = {
            {"input_shape", input_shape},
            {"num_neurons", num_neurons},
            {"weight_init_method", weight_init_method},
            {"ac_fn", ac_fn}};
        h_layers.push_back(layer_configs);
    }

    void add_layer(int input_shape, int num_neurons,
                   string weight_init_method, string ac_fn,
                   string loss_fn, float lr) {
        layer_configs = {
            {"input_shape", input_shape},
            {"num_neurons", num_neurons},
            {"weight_init_method", weight_init_method},
            {"ac_fn", ac_fn},
            {"loss_fn", loss_fn},
            {"lr", lr}};
        h_layers.push_back(layer_configs);
    }

    float give_weight(string weight_init_method, int n_in, int n_out) {
        if (weight_init_method == "xavier") {
            return xavier(n_in, n_out);
        } else {
            return he(n_in);
        }
    }

    void run_layer(string loss_fn, float yi) {
        activations_.clear();
        zs_.clear();
        deltas_.clear();

        for (int i = 0; i < weights.size(); i++) {
            cout << "----------------" << endl;
            cout << "Layer : " << i << endl;
            for (float w : weights[i]) {
                cout << w << "  ";
            }
            cout << endl;
        }

        for (int i = 0; i < h_layers.size(); i++) {
            run_hidden_layer(h_layers[i], i);
        }

        for (auto a : activations_) {
            cout << "New layer" << endl;
            for (auto aa : a) {
                cout << aa << endl;
            }
        }

        float loss = calcLoss(loss_fn, yi, activations_.back().back());
        cout << "Loss :  " << loss << endl;

        string layer_loss_fn = get<string>(h_layers.back()["loss_fn"]);
        float layer_lr = get<float>(h_layers.back()["lr"]);

        int L = activations_.size() - 1;

        vector<float> delta_L;
        float a = activations_[L][0];

        float dL_da;
        if (layer_loss_fn == "mae") {
            dL_da = gd.mae_grad(yi, a);
        } else {
            dL_da = gd.bce_grad(yi, a);
        }

        string ac = get<string>(h_layers[L]["ac_fn"]);
        float da_dz = (ac == "relu") ? gd.relu_grad(a) : gd.sigmoid_grad(a);

        delta_L.push_back(dL_da * da_dz);
        deltas_.push_back(delta_L);

        for (int l = L - 1; l >= 0; l--) {
            vector<float> delta_layer;
            for (int i = 0; i < activations_[l].size(); i++) {
                float sum = 0.0f;
                for (int j = 0; j < deltas_[0].size(); j++) {
                    sum += deltas_[0][j] *
                           weights[l + 1][j * activations_[l].size() + i];
                }

                string ac = get<string>(h_layers[l]["ac_fn"]);
                float da_dz =
                    (ac == "relu")
                        ? gd.relu_grad(activations_[l][i])
                        : gd.sigmoid_grad(activations_[l][i]);

                delta_layer.push_back(sum * da_dz);
            }
            deltas_.insert(deltas_.begin(), delta_layer);
        }

        for (int l = 0; l < weights.size(); l++) {
            for (int i = 0; i < activations_[l].size(); i++) {
                for (int j = 0;
                     j < (l == 0 ? inputs.size()
                                 : activations_[l - 1].size());
                     j++) {
                    float a_j =
                        (l == 0) ? inputs[j] : activations_[l - 1][j];
                    weights[l][i *
                                   (l == 0 ? inputs.size()
                                           : activations_[l - 1].size()) +
                               j] -=
                        layer_lr * deltas_[l][i] * a_j;
                }
                biases[l][i] -= layer_lr * deltas_[l][i];
            }
        }

        for (const auto &vec : activations_) {
            for (float v : vec) {
                cout << v << " ";
            }
            cout << endl;
        }
    }

    void run_hidden_layer(map<string, variant<string, int, float>> h_layer,
                          int ind_layer) {
        zs_.push_back({});

        int neurons = get<int>(h_layer["num_neurons"]);
        string ac = get<string>(h_layer["ac_fn"]);
        int input_shape = get<int>(h_layer["input_shape"]);

        vector<vector<float>> neurons_weights =
            part_weights(weights[ind_layer], neurons, input_shape);

        vector<float> activations_layer;
        for (int i = 0; i < neurons_weights.size(); i++) {
            float a = (ind_layer == 0)
                          ? run_neuron(inputs, ac, neurons_weights[i],
                                       biases[ind_layer][i])
                          : run_neuron(activations_.back(), ac,
                                       neurons_weights[i],
                                       biases[ind_layer][i]);
            activations_layer.push_back(a);
        }

        activations_.push_back(activations_layer);
    }

    vector<vector<float>> part_weights(vector<float> weight_part,
                                       int num_neurons, int input_size) {
        vector<vector<float>> res;
        int k = 0;
        for (int i = 0; i < num_neurons; i++) {
            vector<float> neuron_weights;
            for (int j = 0; j < input_size; j++) {
                neuron_weights.push_back(weight_part[k++]);
            }
            res.push_back(neuron_weights);
        }
        return res;
    }

    float run_neuron(vector<float> inputs, string ac_fn,
                     vector<float> weight_, float bias) {
        float z = 0.0;
        for (int i = 0; i < inputs.size(); i++) {
            z += inputs[i] * weight_[i];
        }
        z += bias;
        cout << "z=" << z << endl;
        zs_.back().push_back(z);
        return (ac_fn == "relu") ? af.ReLU(z) : af.sigmoid(z);
    }

    float calcLoss(string loss_fn, float yi, float xi) {
        if (loss_fn == "mae") {
            return lf.mae(yi, xi);
        } else if (loss_fn == "bce") {
            return lf.bce(yi, xi);
        }
        cout << "Unknown Loss.";
        return 0.0;
    }

    float grad(string loss, string ac_fn, float y_loss, float a, float xi) {
        float loss_gradient = (loss == "mae") ? gd.mae_grad(y_loss, a)
                                              : gd.bce_grad(y_loss, a);
        float ac_gradient =
            (ac_fn == "relu") ? gd.relu_grad(a) : gd.sigmoid_grad(a);
        return loss_gradient * ac_gradient * xi;
    }

    void train(vector<vector<float>> X, vector<float> Y, int epochs) {
        for (int epoch = 0; epoch < epochs; epoch++) {
            float total_loss = 0.0f;
            for (int i = 0; i < X.size(); i++) {
                add_input(X[i]);
                run_layer(get<string>(h_layers.back()["loss_fn"]), Y[i]);
                total_loss +=
                    calcLoss(get<string>(h_layers.back()["loss_fn"]), Y[i],
                             activations_.back().back());
            }
            cout << "For epoch : " << epoch + 1 << "/"
                 << "- Loss :" << total_loss / X.size() << endl;
        }
    }
};

int main() {
    ANN ann;

    vector<vector<float>> X = {{0.2, 0.9}, {0.5, 0.1}, {0.8, 0.7}, {0.3, 0.4}};
    vector<float> Y = {0.5, 0.2, 0.8, 0.4};

    ann.add_layer(2, 2, "he", "relu");
    ann.add_layer(2, 3, "he", "relu");
    ann.add_layer(3, 1, "he", "sigmoid", "mae", 0.1);
    ann.build();
    ann.train(X, Y, 100);

    return 0;
}


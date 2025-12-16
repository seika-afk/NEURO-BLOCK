#ifndef NEUROBLOCK_H
#define NEUROBLOCK_H

#include <iostream>
#include <vector>
#include <stdexcept>
#include <random>

using namespace std;

template<typename T>
int ndim_global(const T&);

template<typename T>
int ndim_global(const vector<T>& v);

class neuroBlock {
public:
    vector<vector<float>> neuros;

    neuroBlock(vector<vector<float>> provided_neuros);

    void printBlock();
    pair<int,int> shape();
    int ndim();
    int size();

    vector<vector<float>> addition(neuroBlock neuro2);
    vector<vector<float>> subtract(neuroBlock neuro2);
    vector<vector<float>> matmul(neuroBlock neuro2);
    vector<vector<float>> T();
    vector<vector<float>> dotproduct(neuroBlock neuro2);

    vector<float> flat();
    vector<vector<float>> reshape(pair<int,int> dims);

    vector<vector<float>> zeroes(pair<int,int> dims);
    vector<vector<float>> ones(pair<int,int> dims);
    vector<vector<float>> random(pair<int,int> dims, pair<float,float> range);
};

#endif


"use client"

import { useState } from "react"
import dynamic from "next/dynamic"
import { AppLayout } from "@/components/layout/app-layout"
import {
  Card,
  CardContent,
  CardDescription,
  CardHeader,
  CardTitle,
} from "@/components/ui/card"
import { Badge } from "@/components/ui/badge"
import { Progress } from "@/components/ui/progress"
import { Button } from "@/components/ui/button"
import { Tabs, TabsContent, TabsList, TabsTrigger } from "@/components/ui/tabs"
import { CheckCircle2, Medal, Trophy, Award, Info } from "lucide-react"

// Dynamically import recharts to avoid SSR issues
const BarChart = dynamic(() => import("recharts").then(mod => mod.BarChart), { ssr: false })
const Bar = dynamic(() => import("recharts").then(mod => mod.Bar), { ssr: false })
const XAxis = dynamic(() => import("recharts").then(mod => mod.XAxis), { ssr: false })
const YAxis = dynamic(() => import("recharts").then(mod => mod.YAxis), { ssr: false })
const CartesianGrid = dynamic(() => import("recharts").then(mod => mod.CartesianGrid), { ssr: false })
const ResponsiveContainer = dynamic(() => import("recharts").then(mod => mod.ResponsiveContainer), { ssr: false })
const Tooltip = dynamic(() => import("recharts").then(mod => mod.Tooltip), { ssr: false })
const Legend = dynamic(() => import("recharts").then(mod => mod.Legend), { ssr: false })
const RadarChart = dynamic(() => import("recharts").then(mod => mod.RadarChart), { ssr: false })
const PolarGrid = dynamic(() => import("recharts").then(mod => mod.PolarGrid), { ssr: false })
const PolarAngleAxis = dynamic(() => import("recharts").then(mod => mod.PolarAngleAxis), { ssr: false })
const PolarRadiusAxis = dynamic(() => import("recharts").then(mod => mod.PolarRadiusAxis), { ssr: false })
const Radar = dynamic(() => import("recharts").then(mod => mod.Radar), { ssr: false })

const models = [
  {
    name: "Logistic Regression",
    accuracy: 80.7,
    precision: 66.2,
    recall: 54.1,
    f1: 59.6,
    rocAuc: 84.53,
    trainTime: "0.8s",
    isBest: true,
    description: "Simple, interpretable linear model. Best for understanding feature importance.",
  },
  {
    name: "Random Forest",
    accuracy: 79.6,
    precision: 65.8,
    recall: 46.2,
    f1: 54.3,
    rocAuc: 83.13,
    trainTime: "4.2s",
    isBest: false,
    description: "Ensemble of decision trees. Good balance of accuracy and interpretability.",
  },
  {
    name: "Gradient Boosting",
    accuracy: 80.4,
    precision: 67.1,
    recall: 49.5,
    f1: 57.0,
    rocAuc: 84.42,
    trainTime: "12.3s",
    isBest: false,
    description: "Sequential ensemble method. Strong performance on tabular data.",
  },
  {
    name: "XGBoost",
    accuracy: 80.1,
    precision: 66.0,
    recall: 49.1,
    f1: 56.3,
    rocAuc: 83.67,
    trainTime: "3.5s",
    isBest: false,
    description: "Optimized gradient boosting. Fast and accurate.",
  },
  {
    name: "LightGBM",
    accuracy: 80.0,
    precision: 65.2,
    recall: 50.4,
    f1: 56.9,
    rocAuc: 84.11,
    trainTime: "1.2s",
    isBest: false,
    description: "Light gradient boosting. Very fast training.",
  },
  {
    name: "CatBoost",
    accuracy: 80.2,
    precision: 65.5,
    recall: 51.5,
    f1: 57.7,
    rocAuc: 84.31,
    trainTime: "8.7s",
    isBest: false,
    description: "Handles categorical features natively. Robust performance.",
  },
  {
    name: "SVM",
    accuracy: 79.8,
    precision: 68.2,
    recall: 41.0,
    f1: 51.2,
    rocAuc: 80.41,
    trainTime: "15.6s",
    isBest: false,
    description: "Support Vector Machine. Good for high-dimensional data.",
  },
  {
    name: "K-Nearest Neighbors",
    accuracy: 75.8,
    precision: 53.9,
    recall: 43.6,
    f1: 48.2,
    rocAuc: 74.73,
    trainTime: "0.1s",
    isBest: false,
    description: "Instance-based learning. Simple but effective baseline.",
  },
  {
    name: "Neural Network",
    accuracy: 79.5,
    precision: 63.5,
    recall: 49.3,
    f1: 55.5,
    rocAuc: 82.89,
    trainTime: "25.4s",
    isBest: false,
    description: "Deep learning model. Powerful but requires more data.",
  },
]

const chartData = models.map((m) => ({
  name: m.name.length > 12 ? m.name.substring(0, 12) + "..." : m.name,
  "ROC-AUC": m.rocAuc,
  Accuracy: m.accuracy,
  F1: m.f1,
}))

const radarData = [
  { metric: "ROC-AUC", "Logistic Regression": 84.53, XGBoost: 83.67, "Neural Network": 82.89 },
  { metric: "Accuracy", "Logistic Regression": 80.7, XGBoost: 80.1, "Neural Network": 79.5 },
  { metric: "Precision", "Logistic Regression": 66.2, XGBoost: 66.0, "Neural Network": 63.5 },
  { metric: "Recall", "Logistic Regression": 54.1, XGBoost: 49.1, "Neural Network": 49.3 },
  { metric: "F1 Score", "Logistic Regression": 59.6, XGBoost: 56.3, "Neural Network": 55.5 },
]

export default function ModelsPage() {
  const [selectedModel, setSelectedModel] = useState(models[0])

  const getRankIcon = (index: number) => {
    if (index === 0) return <Trophy className="size-5 text-yellow-500" />
    if (index === 1) return <Medal className="size-5 text-gray-400" />
    if (index === 2) return <Award className="size-5 text-amber-600" />
    return <span className="text-sm text-muted-foreground">{index + 1}</span>
  }

  const sortedModels = [...models].sort((a, b) => b.rocAuc - a.rocAuc)

  return (
    <AppLayout
      title="Model Comparison"
      description="Compare performance across all trained models"
    >
      <Tabs defaultValue="comparison" className="space-y-4">
        <TabsList>
          <TabsTrigger value="comparison">Comparison</TabsTrigger>
          <TabsTrigger value="details">Model Details</TabsTrigger>
          <TabsTrigger value="leaderboard">Leaderboard</TabsTrigger>
        </TabsList>

        <TabsContent value="comparison" className="space-y-4">
          {/* Best Model Card */}
          <Card className="border-primary/50 bg-primary/5">
            <CardHeader>
              <div className="flex items-center justify-between">
                <div className="flex items-center gap-2">
                  <Trophy className="size-6 text-yellow-500" />
                  <CardTitle>Best Performing Model</CardTitle>
                </div>
                <Badge className="bg-green-500 text-white">Active</Badge>
              </div>
            </CardHeader>
            <CardContent>
              <div className="grid gap-6 md:grid-cols-2 lg:grid-cols-4">
                <div>
                  <h3 className="text-2xl font-bold">Logistic Regression</h3>
                  <p className="text-sm text-muted-foreground">
                    Selected based on ROC-AUC score
                  </p>
                </div>
                <div className="space-y-1">
                  <p className="text-sm text-muted-foreground">ROC-AUC Score</p>
                  <p className="text-3xl font-bold text-primary">84.53%</p>
                </div>
                <div className="space-y-1">
                  <p className="text-sm text-muted-foreground">Accuracy</p>
                  <p className="text-3xl font-bold">80.7%</p>
                </div>
                <div className="space-y-1">
                  <p className="text-sm text-muted-foreground">Training Time</p>
                  <p className="text-3xl font-bold">0.8s</p>
                </div>
              </div>
            </CardContent>
          </Card>

          {/* Charts */}
          <div className="grid gap-4 lg:grid-cols-2">
            <Card>
              <CardHeader>
                <CardTitle>Performance Comparison</CardTitle>
                <CardDescription>Key metrics across all models</CardDescription>
              </CardHeader>
              <CardContent>
                <div className="h-[400px]">
                  <ResponsiveContainer width="100%" height="100%" minWidth={0} minHeight={0}>
                    <BarChart data={chartData} layout="vertical">
                      <CartesianGrid strokeDasharray="3 3" className="stroke-muted" />
                      <XAxis type="number" domain={[0, 100]} className="text-xs" />
                      <YAxis dataKey="name" type="category" className="text-xs" width={100} />
                      <Tooltip
                        contentStyle={{
                          backgroundColor: "hsl(var(--card))",
                          border: "1px solid hsl(var(--border))",
                          borderRadius: "8px",
                        }}
                      />
                      <Legend />
                      <Bar dataKey="ROC-AUC" fill="#3b82f6" radius={[0, 4, 4, 0]} />
                      <Bar dataKey="Accuracy" fill="#22c55e" radius={[0, 4, 4, 0]} />
                      <Bar dataKey="F1" fill="#8b5cf6" radius={[0, 4, 4, 0]} />
                    </BarChart>
                  </ResponsiveContainer>
                </div>
              </CardContent>
            </Card>

            <Card>
              <CardHeader>
                <CardTitle>Top 3 Models Comparison</CardTitle>
                <CardDescription>Radar chart of top performers</CardDescription>
              </CardHeader>
              <CardContent>
                <div className="h-[400px]">
                  <ResponsiveContainer width="100%" height="100%" minWidth={0} minHeight={0}>
                    <RadarChart data={radarData}>
                      <PolarGrid className="stroke-muted" />
                      <PolarAngleAxis dataKey="metric" className="text-xs" />
                      <PolarRadiusAxis angle={30} domain={[0, 100]} className="text-xs" />
                      <Radar
                        name="Logistic Regression"
                        dataKey="Logistic Regression"
                        stroke="#3b82f6"
                        fill="#3b82f6"
                        fillOpacity={0.3}
                      />
                      <Radar
                        name="XGBoost"
                        dataKey="XGBoost"
                        stroke="#22c55e"
                        fill="#22c55e"
                        fillOpacity={0.3}
                      />
                      <Radar
                        name="Neural Network"
                        dataKey="Neural Network"
                        stroke="#8b5cf6"
                        fill="#8b5cf6"
                        fillOpacity={0.3}
                      />
                      <Legend />
                      <Tooltip
                        contentStyle={{
                          backgroundColor: "hsl(var(--card))",
                          border: "1px solid hsl(var(--border))",
                          borderRadius: "8px",
                        }}
                      />
                    </RadarChart>
                  </ResponsiveContainer>
                </div>
              </CardContent>
            </Card>
          </div>
        </TabsContent>

        <TabsContent value="details" className="space-y-4">
          <div className="grid gap-4 lg:grid-cols-3">
            {/* Model Selector */}
            <Card>
              <CardHeader>
                <CardTitle>Select Model</CardTitle>
                <CardDescription>Click to view details</CardDescription>
              </CardHeader>
              <CardContent className="space-y-2">
                {models.map((model) => (
                  <Button
                    key={model.name}
                    variant={selectedModel.name === model.name ? "default" : "outline"}
                    className="w-full justify-between"
                    onClick={() => setSelectedModel(model)}
                  >
                    <span className="truncate">{model.name}</span>
                    {model.isBest && <CheckCircle2 className="size-4 text-green-500" />}
                  </Button>
                ))}
              </CardContent>
            </Card>

            {/* Model Details */}
            <Card className="lg:col-span-2">
              <CardHeader>
                <div className="flex items-center justify-between">
                  <div>
                    <CardTitle className="flex items-center gap-2">
                      {selectedModel.name}
                      {selectedModel.isBest && (
                        <Badge className="bg-green-500 text-white">Best</Badge>
                      )}
                    </CardTitle>
                    <CardDescription>{selectedModel.description}</CardDescription>
                  </div>
                </div>
              </CardHeader>
              <CardContent className="space-y-6">
                <div className="grid gap-4 sm:grid-cols-2 lg:grid-cols-3">
                  <div className="rounded-lg border p-4">
                    <p className="text-sm text-muted-foreground">ROC-AUC</p>
                    <p className="text-2xl font-bold text-primary">{selectedModel.rocAuc}%</p>
                  </div>
                  <div className="rounded-lg border p-4">
                    <p className="text-sm text-muted-foreground">Accuracy</p>
                    <p className="text-2xl font-bold">{selectedModel.accuracy}%</p>
                  </div>
                  <div className="rounded-lg border p-4">
                    <p className="text-sm text-muted-foreground">Training Time</p>
                    <p className="text-2xl font-bold">{selectedModel.trainTime}</p>
                  </div>
                </div>

                <div className="space-y-4">
                  <div className="space-y-2">
                    <div className="flex justify-between">
                      <span className="text-sm text-muted-foreground">Precision</span>
                      <span className="font-medium">{selectedModel.precision}%</span>
                    </div>
                    <Progress value={selectedModel.precision} />
                  </div>
                  <div className="space-y-2">
                    <div className="flex justify-between">
                      <span className="text-sm text-muted-foreground">Recall</span>
                      <span className="font-medium">{selectedModel.recall}%</span>
                    </div>
                    <Progress value={selectedModel.recall} />
                  </div>
                  <div className="space-y-2">
                    <div className="flex justify-between">
                      <span className="text-sm text-muted-foreground">F1 Score</span>
                      <span className="font-medium">{selectedModel.f1}%</span>
                    </div>
                    <Progress value={selectedModel.f1} />
                  </div>
                </div>

                <div className="flex items-start gap-2 rounded-lg bg-muted/50 p-4">
                  <Info className="mt-0.5 size-4 text-muted-foreground" />
                  <p className="text-sm text-muted-foreground">
                    {selectedModel.isBest
                      ? "This model is currently deployed in production for making predictions."
                      : "This model can be deployed by updating the model configuration."}
                  </p>
                </div>
              </CardContent>
            </Card>
          </div>
        </TabsContent>

        <TabsContent value="leaderboard" className="space-y-4">
          <Card>
            <CardHeader>
              <CardTitle>Model Leaderboard</CardTitle>
              <CardDescription>All models ranked by ROC-AUC score</CardDescription>
            </CardHeader>
            <CardContent>
              <div className="space-y-4">
                {sortedModels.map((model, index) => (
                  <div
                    key={model.name}
                    className={`flex items-center justify-between rounded-lg border p-4 ${
                      index === 0 ? "border-yellow-500 bg-yellow-500/5" : ""
                    }`}
                  >
                    <div className="flex items-center gap-4">
                      <div className="flex size-10 items-center justify-center">
                        {getRankIcon(index)}
                      </div>
                      <div>
                        <div className="flex items-center gap-2">
                          <h4 className="font-medium">{model.name}</h4>
                          {model.isBest && (
                            <Badge className="bg-green-500 text-white">Active</Badge>
                          )}
                        </div>
                        <p className="text-sm text-muted-foreground">{model.description}</p>
                      </div>
                    </div>
                    <div className="flex items-center gap-6">
                      <div className="text-right">
                        <p className="text-sm text-muted-foreground">ROC-AUC</p>
                        <p className="text-lg font-bold">{model.rocAuc}%</p>
                      </div>
                      <div className="text-right">
                        <p className="text-sm text-muted-foreground">Accuracy</p>
                        <p className="text-lg font-bold">{model.accuracy}%</p>
                      </div>
                      <div className="text-right">
                        <p className="text-sm text-muted-foreground">F1</p>
                        <p className="text-lg font-bold">{model.f1}%</p>
                      </div>
                    </div>
                  </div>
                ))}
              </div>
            </CardContent>
          </Card>
        </TabsContent>
      </Tabs>
    </AppLayout>
  )
}

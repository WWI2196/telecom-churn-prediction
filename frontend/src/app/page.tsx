"use client"

import { useState, useEffect } from "react"
import Link from "next/link"
import dynamic from "next/dynamic"
import {
  Users,
  UserX,
  TrendingUp,
  Activity,
  ArrowUpRight,
  UserSearch,
} from "lucide-react"
import {
  Card,
  CardContent,
  CardDescription,
  CardHeader,
  CardTitle,
} from "@/components/ui/card"
import { Badge } from "@/components/ui/badge"
import { Progress } from "@/components/ui/progress"
import { Tabs, TabsContent, TabsList, TabsTrigger } from "@/components/ui/tabs"
import { Button } from "@/components/ui/button"
import { AppLayout } from "@/components/layout/app-layout"
import { getPredictionHistory, type PredictionHistory } from "@/lib/prediction-history"

// Dynamically import recharts to avoid SSR issues
const AreaChart = dynamic(() => import("recharts").then(mod => mod.AreaChart), { ssr: false })
const Area = dynamic(() => import("recharts").then(mod => mod.Area), { ssr: false })
const BarChart = dynamic(() => import("recharts").then(mod => mod.BarChart), { ssr: false })
const Bar = dynamic(() => import("recharts").then(mod => mod.Bar), { ssr: false })
const XAxis = dynamic(() => import("recharts").then(mod => mod.XAxis), { ssr: false })
const YAxis = dynamic(() => import("recharts").then(mod => mod.YAxis), { ssr: false })
const CartesianGrid = dynamic(() => import("recharts").then(mod => mod.CartesianGrid), { ssr: false })
const ResponsiveContainer = dynamic(() => import("recharts").then(mod => mod.ResponsiveContainer), { ssr: false })
const Tooltip = dynamic(() => import("recharts").then(mod => mod.Tooltip), { ssr: false })
const Legend = dynamic(() => import("recharts").then(mod => mod.Legend), { ssr: false })
const PieChart = dynamic(() => import("recharts").then(mod => mod.PieChart), { ssr: false })
const Pie = dynamic(() => import("recharts").then(mod => mod.Pie), { ssr: false })
const Cell = dynamic(() => import("recharts").then(mod => mod.Cell), { ssr: false })

const monthlyData = [
  { month: "Jan", churn: 145, retained: 1200 },
  { month: "Feb", churn: 132, retained: 1180 },
  { month: "Mar", churn: 168, retained: 1150 },
  { month: "Apr", churn: 142, retained: 1220 },
  { month: "May", churn: 125, retained: 1280 },
  { month: "Jun", churn: 118, retained: 1320 },
]

const churnByReason = [
  { name: "Price", value: 35, color: "#ef4444" },
  { name: "Service", value: 25, color: "#f97316" },
  { name: "Competition", value: 20, color: "#eab308" },
  { name: "Moving", value: 12, color: "#22c55e" },
  { name: "Other", value: 8, color: "#3b82f6" },
]

const riskDistribution = [
  { risk: "Low", count: 4520, percentage: 64 },
  { risk: "Medium", count: 1680, percentage: 24 },
  { risk: "High", count: 840, percentage: 12 },
]

export default function Dashboard() {
  // Initialize with data from localStorage (will be empty array on SSR)
  const [predictions, setPredictions] = useState<PredictionHistory[]>(() => {
    if (typeof window === "undefined") return []
    return getPredictionHistory()
  })

  useEffect(() => {
    // Listen for updates from other components
    const handleUpdate = () => {
      setPredictions(getPredictionHistory())
    }

    window.addEventListener("prediction-updated", handleUpdate)
    return () => window.removeEventListener("prediction-updated", handleUpdate)
  }, [])

  // Calculate stats from predictions
  const totalPredictions = predictions.length
  const highRiskCount = predictions.filter(p => p.risk_level === "High").length
  const avgChurnProb = predictions.length > 0 
    ? predictions.reduce((acc, p) => acc + p.churn_probability, 0) / predictions.length 
    : 0

  return (
    <AppLayout
      title="Dashboard"
      description="Overview of customer churn predictions and analytics"
    >
      <Tabs defaultValue="overview" className="space-y-4">
        <TabsList>
          <TabsTrigger value="overview">Overview</TabsTrigger>
          <TabsTrigger value="analytics">Analytics</TabsTrigger>
        </TabsList>

        <TabsContent value="overview" className="space-y-4">
          {/* Stats Cards */}
          <div className="grid gap-4 md:grid-cols-2 lg:grid-cols-4">
            <Card>
              <CardHeader className="flex flex-row items-center justify-between space-y-0 pb-2">
                <CardTitle className="text-sm font-medium">
                  Total Predictions
                </CardTitle>
                <Users className="size-4 text-muted-foreground" />
              </CardHeader>
              <CardContent>
                <div className="text-2xl font-bold">{totalPredictions}</div>
                <div className="flex items-center text-xs text-muted-foreground">
                  <span>Predictions made in this session</span>
                </div>
              </CardContent>
            </Card>

            <Card>
              <CardHeader className="flex flex-row items-center justify-between space-y-0 pb-2">
                <CardTitle className="text-sm font-medium">
                  High Risk Customers
                </CardTitle>
                <UserX className="size-4 text-muted-foreground" />
              </CardHeader>
              <CardContent>
                <div className="text-2xl font-bold">{highRiskCount}</div>
                <div className="flex items-center text-xs text-muted-foreground">
                  {highRiskCount > 0 ? (
                    <>
                      <ArrowUpRight className="mr-1 size-3 text-red-500" />
                      <span className="text-red-500">
                        {((highRiskCount / totalPredictions) * 100).toFixed(0)}%
                      </span>
                      <span className="ml-1">of predictions</span>
                    </>
                  ) : (
                    <span>No high risk predictions yet</span>
                  )}
                </div>
              </CardContent>
            </Card>

            <Card>
              <CardHeader className="flex flex-row items-center justify-between space-y-0 pb-2">
                <CardTitle className="text-sm font-medium">Avg. Churn Probability</CardTitle>
                <TrendingUp className="size-4 text-muted-foreground" />
              </CardHeader>
              <CardContent>
                <div className="text-2xl font-bold">
                  {totalPredictions > 0 ? `${(avgChurnProb * 100).toFixed(1)}%` : "N/A"}
                </div>
                <div className="flex items-center text-xs text-muted-foreground">
                  <span>Average across all predictions</span>
                </div>
              </CardContent>
            </Card>

            <Card>
              <CardHeader className="flex flex-row items-center justify-between space-y-0 pb-2">
                <CardTitle className="text-sm font-medium">
                  Model Accuracy
                </CardTitle>
                <Activity className="size-4 text-muted-foreground" />
              </CardHeader>
              <CardContent>
                <div className="text-2xl font-bold">84.5%</div>
                <div className="flex items-center text-xs text-muted-foreground">
                  <span>ROC-AUC Score</span>
                </div>
              </CardContent>
            </Card>
          </div>

          {/* Charts Row */}
          <div className="grid gap-4 md:grid-cols-2 lg:grid-cols-7">
            <Card className="lg:col-span-4">
              <CardHeader>
                <CardTitle>Churn Trend</CardTitle>
                <CardDescription>
                  Monthly churn vs retained customers
                </CardDescription>
              </CardHeader>
              <CardContent>
                <div className="h-[300px] w-full">
                  <ResponsiveContainer width="100%" height="100%" minWidth={0} minHeight={0}>
                    <AreaChart data={monthlyData}>
                      <defs>
                        <linearGradient
                          id="colorRetained"
                          x1="0"
                          y1="0"
                          x2="0"
                          y2="1"
                        >
                          <stop
                            offset="5%"
                            stopColor="#22c55e"
                            stopOpacity={0.3}
                          />
                          <stop
                            offset="95%"
                            stopColor="#22c55e"
                            stopOpacity={0}
                          />
                        </linearGradient>
                        <linearGradient
                          id="colorChurn"
                          x1="0"
                          y1="0"
                          x2="0"
                          y2="1"
                        >
                          <stop
                            offset="5%"
                            stopColor="#ef4444"
                            stopOpacity={0.3}
                          />
                          <stop
                            offset="95%"
                            stopColor="#ef4444"
                            stopOpacity={0}
                          />
                        </linearGradient>
                      </defs>
                      <CartesianGrid strokeDasharray="3 3" className="stroke-muted" />
                      <XAxis dataKey="month" className="text-xs" />
                      <YAxis className="text-xs" />
                      <Tooltip
                        contentStyle={{
                          backgroundColor: "hsl(var(--card))",
                          border: "1px solid hsl(var(--border))",
                          borderRadius: "8px",
                        }}
                      />
                      <Legend />
                      <Area
                        type="monotone"
                        dataKey="retained"
                        stroke="#22c55e"
                        fillOpacity={1}
                        fill="url(#colorRetained)"
                        name="Retained"
                      />
                      <Area
                        type="monotone"
                        dataKey="churn"
                        stroke="#ef4444"
                        fillOpacity={1}
                        fill="url(#colorChurn)"
                        name="Churned"
                      />
                    </AreaChart>
                  </ResponsiveContainer>
                </div>
              </CardContent>
            </Card>

            <Card className="lg:col-span-3">
              <CardHeader>
                <CardTitle>Churn by Reason</CardTitle>
                <CardDescription>Primary reasons for customer churn</CardDescription>
              </CardHeader>
              <CardContent>
                <div className="h-[300px] w-full">
                  <ResponsiveContainer width="100%" height="100%" minWidth={0} minHeight={0}>
                    <PieChart>
                      <Pie
                        data={churnByReason}
                        cx="50%"
                        cy="50%"
                        innerRadius={60}
                        outerRadius={100}
                        paddingAngle={2}
                        dataKey="value"
                      >
                        {churnByReason.map((entry, index) => (
                          <Cell key={`cell-${index}`} fill={entry.color} />
                        ))}
                      </Pie>
                      <Tooltip
                        contentStyle={{
                          backgroundColor: "hsl(var(--card))",
                          border: "1px solid hsl(var(--border))",
                          borderRadius: "8px",
                        }}
                        formatter={(value) => [`${value}%`, "Percentage"]}
                      />
                      <Legend />
                    </PieChart>
                  </ResponsiveContainer>
                </div>
              </CardContent>
            </Card>
          </div>

          {/* Risk Distribution & Recent Predictions */}
          <div className="grid gap-4 md:grid-cols-2 lg:grid-cols-7">
            <Card className="lg:col-span-3">
              <CardHeader>
                <CardTitle>Risk Distribution</CardTitle>
                <CardDescription>Customer distribution by risk level</CardDescription>
              </CardHeader>
              <CardContent className="space-y-4">
                {riskDistribution.map((item) => (
                  <div key={item.risk} className="space-y-2">
                    <div className="flex items-center justify-between">
                      <div className="flex items-center gap-2">
                        <Badge
                          variant={
                            item.risk === "High"
                              ? "destructive"
                              : item.risk === "Medium"
                              ? "warning"
                              : "success"
                          }
                        >
                          {item.risk}
                        </Badge>
                        <span className="text-sm text-muted-foreground">
                          {item.count.toLocaleString()} customers
                        </span>
                      </div>
                      <span className="text-sm font-medium">{item.percentage}%</span>
                    </div>
                    <Progress
                      value={item.percentage}
                      className={
                        item.risk === "High"
                          ? "[&>div]:bg-red-500"
                          : item.risk === "Medium"
                          ? "[&>div]:bg-yellow-500"
                          : "[&>div]:bg-green-500"
                      }
                    />
                  </div>
                ))}
              </CardContent>
            </Card>

            <Card className="lg:col-span-4">
              <CardHeader>
                <CardTitle>Recent Predictions</CardTitle>
                <CardDescription>Latest customer churn predictions</CardDescription>
              </CardHeader>
              <CardContent>
                {predictions.length === 0 ? (
                  <div className="flex flex-col items-center justify-center py-8 text-center">
                    <UserSearch className="mb-3 size-12 text-muted-foreground opacity-50" />
                    <p className="mb-4 text-sm text-muted-foreground">
                      No predictions yet. Start by predicting customer churn.
                    </p>
                    <Link href="/predict">
                      <Button>
                        <UserSearch className="mr-2 size-4" />
                        Make a Prediction
                      </Button>
                    </Link>
                  </div>
                ) : (
                  <div className="space-y-4">
                    {predictions.slice(0, 5).map((prediction) => (
                      <div
                        key={prediction.id}
                        className="flex items-center justify-between rounded-lg border p-3"
                      >
                        <div className="flex items-center gap-3">
                          <div className="flex size-10 items-center justify-center rounded-full bg-muted">
                            {prediction.customer_id.charAt(0).toUpperCase()}
                          </div>
                          <div>
                            <p className="font-medium">{prediction.customer_id}</p>
                            <p className="text-xs text-muted-foreground">
                              {prediction.contract} · {new Date(prediction.timestamp).toLocaleDateString()}
                            </p>
                          </div>
                        </div>
                        <div className="flex items-center gap-2">
                          <Badge
                            variant={
                              prediction.risk_level === "High"
                                ? "destructive"
                                : prediction.risk_level === "Medium"
                                ? "warning"
                                : "success"
                            }
                          >
                            {(prediction.churn_probability * 100).toFixed(0)}%
                          </Badge>
                        </div>
                      </div>
                    ))}
                    {predictions.length > 5 && (
                      <p className="text-center text-xs text-muted-foreground">
                        + {predictions.length - 5} more predictions
                      </p>
                    )}
                  </div>
                )}
              </CardContent>
            </Card>
          </div>
        </TabsContent>

        <TabsContent value="analytics" className="space-y-4">
          <div className="grid gap-4 md:grid-cols-2">
            <Card>
              <CardHeader>
                <CardTitle>Monthly Churn Analysis</CardTitle>
                <CardDescription>Comparison of churned customers by month</CardDescription>
              </CardHeader>
              <CardContent>
                <div className="h-[350px] w-full">
                  <ResponsiveContainer width="100%" height="100%" minWidth={0} minHeight={0}>
                    <BarChart data={monthlyData}>
                      <CartesianGrid strokeDasharray="3 3" className="stroke-muted" />
                      <XAxis dataKey="month" className="text-xs" />
                      <YAxis className="text-xs" />
                      <Tooltip
                        contentStyle={{
                          backgroundColor: "hsl(var(--card))",
                          border: "1px solid hsl(var(--border))",
                          borderRadius: "8px",
                        }}
                      />
                      <Legend />
                      <Bar dataKey="churn" fill="#ef4444" name="Churned" radius={[4, 4, 0, 0]} />
                      <Bar dataKey="retained" fill="#22c55e" name="Retained" radius={[4, 4, 0, 0]} />
                    </BarChart>
                  </ResponsiveContainer>
                </div>
              </CardContent>
            </Card>

            <Card>
              <CardHeader>
                <CardTitle>Key Metrics</CardTitle>
                <CardDescription>Important performance indicators</CardDescription>
              </CardHeader>
              <CardContent className="space-y-6">
                <div className="space-y-2">
                  <div className="flex justify-between">
                    <span className="text-sm text-muted-foreground">Model Precision</span>
                    <span className="font-medium">82.3%</span>
                  </div>
                  <Progress value={82.3} />
                </div>
                <div className="space-y-2">
                  <div className="flex justify-between">
                    <span className="text-sm text-muted-foreground">Model Recall</span>
                    <span className="font-medium">78.9%</span>
                  </div>
                  <Progress value={78.9} />
                </div>
                <div className="space-y-2">
                  <div className="flex justify-between">
                    <span className="text-sm text-muted-foreground">F1 Score</span>
                    <span className="font-medium">80.5%</span>
                  </div>
                  <Progress value={80.5} />
                </div>
                <div className="space-y-2">
                  <div className="flex justify-between">
                    <span className="text-sm text-muted-foreground">ROC-AUC</span>
                    <span className="font-medium">84.5%</span>
                  </div>
                  <Progress value={84.5} />
                </div>
              </CardContent>
            </Card>
          </div>
        </TabsContent>
      </Tabs>
    </AppLayout>
  )
}

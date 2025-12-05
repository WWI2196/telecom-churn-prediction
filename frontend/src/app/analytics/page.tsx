"use client"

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
import { Tabs, TabsContent, TabsList, TabsTrigger } from "@/components/ui/tabs"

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
const LineChart = dynamic(() => import("recharts").then(mod => mod.LineChart), { ssr: false })
const Line = dynamic(() => import("recharts").then(mod => mod.Line), { ssr: false })

const featureImportance = [
  { feature: "Contract Type", importance: 0.28 },
  { feature: "Tenure", importance: 0.22 },
  { feature: "Monthly Charges", importance: 0.18 },
  { feature: "Internet Service", importance: 0.12 },
  { feature: "Payment Method", importance: 0.08 },
  { feature: "Tech Support", importance: 0.06 },
  { feature: "Online Security", importance: 0.04 },
  { feature: "Senior Citizen", importance: 0.02 },
]

const churnByContract = [
  { contract: "Month-to-month", churned: 1655, retained: 2220, rate: 42.7 },
  { contract: "One year", churned: 166, retained: 1307, rate: 11.3 },
  { contract: "Two year", churned: 48, retained: 1647, rate: 2.8 },
]

const churnByService = [
  { service: "Fiber optic", churned: 1297, retained: 1799, rate: 41.9 },
  { service: "DSL", churned: 459, retained: 1962, rate: 19.0 },
  { service: "No Internet", churned: 113, retained: 1413, rate: 7.4 },
]

const tenureDistribution = [
  { range: "0-12", churned: 1037, retained: 1156, rate: 47.3 },
  { range: "13-24", churned: 318, retained: 612, rate: 34.2 },
  { range: "25-48", churned: 342, retained: 1368, rate: 20.0 },
  { range: "49-72", churned: 172, retained: 2038, rate: 7.8 },
]

const modelMetrics = [
  { metric: "Accuracy", value: 80.5 },
  { metric: "Precision", value: 82.3 },
  { metric: "Recall", value: 78.9 },
  { metric: "F1 Score", value: 80.5 },
  { metric: "ROC-AUC", value: 84.5 },
  { metric: "Specificity", value: 81.2 },
]

const monthlyTrend = [
  { month: "Jan", precision: 81, recall: 76, f1: 78 },
  { month: "Feb", precision: 82, recall: 77, f1: 79 },
  { month: "Mar", precision: 80, recall: 79, f1: 79 },
  { month: "Apr", precision: 83, recall: 78, f1: 80 },
  { month: "May", precision: 82, recall: 79, f1: 80 },
  { month: "Jun", precision: 82, recall: 79, f1: 80 },
]

export default function AnalyticsPage() {
  return (
    <AppLayout
      title="Analytics"
      description="Deep dive into churn patterns and model performance"
    >
      <Tabs defaultValue="patterns" className="space-y-4">
        <TabsList>
          <TabsTrigger value="patterns">Churn Patterns</TabsTrigger>
          <TabsTrigger value="features">Feature Analysis</TabsTrigger>
          <TabsTrigger value="performance">Model Performance</TabsTrigger>
        </TabsList>

        <TabsContent value="patterns" className="space-y-4">
          {/* Churn by Contract */}
          <div className="grid gap-4 lg:grid-cols-2">
            <Card>
              <CardHeader>
                <CardTitle>Churn by Contract Type</CardTitle>
                <CardDescription>
                  Customer churn rates across different contract types
                </CardDescription>
              </CardHeader>
              <CardContent>
                <div className="h-[300px]">
                  <ResponsiveContainer width="100%" height="100%" minWidth={0} minHeight={0}>
                    <BarChart data={churnByContract} layout="vertical">
                      <CartesianGrid strokeDasharray="3 3" className="stroke-muted" />
                      <XAxis type="number" className="text-xs" />
                      <YAxis dataKey="contract" type="category" className="text-xs" width={100} />
                      <Tooltip
                        contentStyle={{
                          backgroundColor: "hsl(var(--card))",
                          border: "1px solid hsl(var(--border))",
                          borderRadius: "8px",
                        }}
                      />
                      <Legend />
                      <Bar dataKey="churned" fill="#ef4444" name="Churned" radius={[0, 4, 4, 0]} />
                      <Bar dataKey="retained" fill="#22c55e" name="Retained" radius={[0, 4, 4, 0]} />
                    </BarChart>
                  </ResponsiveContainer>
                </div>
              </CardContent>
            </Card>

            <Card>
              <CardHeader>
                <CardTitle>Contract Churn Rates</CardTitle>
                <CardDescription>Percentage of customers who churned</CardDescription>
              </CardHeader>
              <CardContent className="space-y-6">
                {churnByContract.map((item) => (
                  <div key={item.contract} className="space-y-2">
                    <div className="flex items-center justify-between">
                      <span className="font-medium">{item.contract}</span>
                      <Badge
                        variant={
                          item.rate > 30
                            ? "destructive"
                            : item.rate > 10
                            ? "warning"
                            : "success"
                        }
                      >
                        {item.rate}% churn
                      </Badge>
                    </div>
                    <Progress
                      value={item.rate}
                      className={
                        item.rate > 30
                          ? "[&>div]:bg-red-500"
                          : item.rate > 10
                          ? "[&>div]:bg-yellow-500"
                          : "[&>div]:bg-green-500"
                      }
                    />
                    <p className="text-xs text-muted-foreground">
                      {item.churned.toLocaleString()} churned / {item.retained.toLocaleString()} retained
                    </p>
                  </div>
                ))}
              </CardContent>
            </Card>
          </div>

          {/* Churn by Service and Tenure */}
          <div className="grid gap-4 lg:grid-cols-2">
            <Card>
              <CardHeader>
                <CardTitle>Churn by Internet Service</CardTitle>
                <CardDescription>Impact of internet service type on churn</CardDescription>
              </CardHeader>
              <CardContent className="space-y-6">
                {churnByService.map((item) => (
                  <div key={item.service} className="space-y-2">
                    <div className="flex items-center justify-between">
                      <span className="font-medium">{item.service}</span>
                      <Badge
                        variant={
                          item.rate > 30
                            ? "destructive"
                            : item.rate > 15
                            ? "warning"
                            : "success"
                        }
                      >
                        {item.rate}% churn
                      </Badge>
                    </div>
                    <Progress
                      value={item.rate}
                      className={
                        item.rate > 30
                          ? "[&>div]:bg-red-500"
                          : item.rate > 15
                          ? "[&>div]:bg-yellow-500"
                          : "[&>div]:bg-green-500"
                      }
                    />
                  </div>
                ))}
              </CardContent>
            </Card>

            <Card>
              <CardHeader>
                <CardTitle>Churn by Tenure</CardTitle>
                <CardDescription>How tenure affects customer retention</CardDescription>
              </CardHeader>
              <CardContent>
                <div className="h-[250px]">
                  <ResponsiveContainer width="100%" height="100%" minWidth={0} minHeight={0}>
                    <BarChart data={tenureDistribution}>
                      <CartesianGrid strokeDasharray="3 3" className="stroke-muted" />
                      <XAxis dataKey="range" className="text-xs" label={{ value: "Months", position: "bottom", offset: -5 }} />
                      <YAxis className="text-xs" />
                      <Tooltip
                        contentStyle={{
                          backgroundColor: "hsl(var(--card))",
                          border: "1px solid hsl(var(--border))",
                          borderRadius: "8px",
                        }}
                        formatter={(value, name) => [value, name === "rate" ? "Churn Rate %" : name]}
                      />
                      <Legend />
                      <Bar dataKey="rate" fill="#8b5cf6" name="Churn Rate %" radius={[4, 4, 0, 0]} />
                    </BarChart>
                  </ResponsiveContainer>
                </div>
              </CardContent>
            </Card>
          </div>
        </TabsContent>

        <TabsContent value="features" className="space-y-4">
          <div className="grid gap-4 lg:grid-cols-2">
            <Card>
              <CardHeader>
                <CardTitle>Feature Importance</CardTitle>
                <CardDescription>
                  Which features contribute most to churn predictions
                </CardDescription>
              </CardHeader>
              <CardContent>
                <div className="h-[400px]">
                  <ResponsiveContainer width="100%" height="100%" minWidth={0} minHeight={0}>
                    <BarChart data={featureImportance} layout="vertical">
                      <CartesianGrid strokeDasharray="3 3" className="stroke-muted" />
                      <XAxis type="number" domain={[0, 0.3]} className="text-xs" />
                      <YAxis dataKey="feature" type="category" className="text-xs" width={120} />
                      <Tooltip
                        contentStyle={{
                          backgroundColor: "hsl(var(--card))",
                          border: "1px solid hsl(var(--border))",
                          borderRadius: "8px",
                        }}
                        formatter={(value) => [`${(Number(value) * 100).toFixed(1)}%`, "Importance"]}
                      />
                      <Bar dataKey="importance" fill="#3b82f6" radius={[0, 4, 4, 0]} />
                    </BarChart>
                  </ResponsiveContainer>
                </div>
              </CardContent>
            </Card>

            <Card>
              <CardHeader>
                <CardTitle>Feature Breakdown</CardTitle>
                <CardDescription>Detailed importance scores</CardDescription>
              </CardHeader>
              <CardContent className="space-y-4">
                {featureImportance.map((item, index) => (
                  <div key={item.feature} className="space-y-2">
                    <div className="flex items-center justify-between">
                      <div className="flex items-center gap-2">
                        <span className="flex size-6 items-center justify-center rounded-full bg-primary text-xs text-primary-foreground">
                          {index + 1}
                        </span>
                        <span className="font-medium">{item.feature}</span>
                      </div>
                      <span className="font-semibold text-primary">
                        {(item.importance * 100).toFixed(1)}%
                      </span>
                    </div>
                    <Progress value={item.importance * 100 * 3.5} />
                  </div>
                ))}
              </CardContent>
            </Card>
          </div>

          {/* Key Insights */}
          <Card>
            <CardHeader>
              <CardTitle>Key Insights</CardTitle>
              <CardDescription>
                Important patterns discovered from feature analysis
              </CardDescription>
            </CardHeader>
            <CardContent>
              <div className="grid gap-4 md:grid-cols-3">
                <div className="rounded-lg border bg-muted/30 p-4">
                  <h4 className="mb-2 font-semibold text-red-600">🔴 High Risk Factors</h4>
                  <ul className="space-y-1 text-sm text-muted-foreground">
                    <li>• Month-to-month contract</li>
                    <li>• Fiber optic internet</li>
                    <li>• Electronic check payment</li>
                    <li>• No tech support</li>
                  </ul>
                </div>
                <div className="rounded-lg border bg-muted/30 p-4">
                  <h4 className="mb-2 font-semibold text-yellow-600">🟡 Medium Risk Factors</h4>
                  <ul className="space-y-1 text-sm text-muted-foreground">
                    <li>• One year contract</li>
                    <li>• DSL internet</li>
                    <li>• Paperless billing</li>
                    <li>• High monthly charges</li>
                  </ul>
                </div>
                <div className="rounded-lg border bg-muted/30 p-4">
                  <h4 className="mb-2 font-semibold text-green-600">🟢 Low Risk Factors</h4>
                  <ul className="space-y-1 text-sm text-muted-foreground">
                    <li>• Two year contract</li>
                    <li>• Automatic payment</li>
                    <li>• Multiple services</li>
                    <li>• Long tenure (&gt;48 months)</li>
                  </ul>
                </div>
              </div>
            </CardContent>
          </Card>
        </TabsContent>

        <TabsContent value="performance" className="space-y-4">
          <div className="grid gap-4 lg:grid-cols-2">
            <Card>
              <CardHeader>
                <CardTitle>Model Metrics Radar</CardTitle>
                <CardDescription>Overall model performance visualization</CardDescription>
              </CardHeader>
              <CardContent>
                <div className="h-[350px]">
                  <ResponsiveContainer width="100%" height="100%" minWidth={0} minHeight={0}>
                    <RadarChart data={modelMetrics}>
                      <PolarGrid className="stroke-muted" />
                      <PolarAngleAxis dataKey="metric" className="text-xs" />
                      <PolarRadiusAxis angle={30} domain={[0, 100]} className="text-xs" />
                      <Radar
                        name="Performance"
                        dataKey="value"
                        stroke="#3b82f6"
                        fill="#3b82f6"
                        fillOpacity={0.3}
                      />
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

            <Card>
              <CardHeader>
                <CardTitle>Metric Details</CardTitle>
                <CardDescription>Individual metric breakdown</CardDescription>
              </CardHeader>
              <CardContent className="space-y-4">
                {modelMetrics.map((item) => (
                  <div key={item.metric} className="space-y-2">
                    <div className="flex justify-between">
                      <span className="text-sm text-muted-foreground">{item.metric}</span>
                      <span className="font-semibold">{item.value}%</span>
                    </div>
                    <Progress value={item.value} />
                  </div>
                ))}
              </CardContent>
            </Card>
          </div>

          {/* Performance Trend */}
          <Card>
            <CardHeader>
              <CardTitle>Performance Trend</CardTitle>
              <CardDescription>Model metrics over the past 6 months</CardDescription>
            </CardHeader>
            <CardContent>
              <div className="h-[300px]">
                <ResponsiveContainer width="100%" height="100%" minWidth={0} minHeight={0}>
                  <LineChart data={monthlyTrend}>
                    <CartesianGrid strokeDasharray="3 3" className="stroke-muted" />
                    <XAxis dataKey="month" className="text-xs" />
                    <YAxis domain={[70, 90]} className="text-xs" />
                    <Tooltip
                      contentStyle={{
                        backgroundColor: "hsl(var(--card))",
                        border: "1px solid hsl(var(--border))",
                        borderRadius: "8px",
                      }}
                    />
                    <Legend />
                    <Line
                      type="monotone"
                      dataKey="precision"
                      stroke="#3b82f6"
                      name="Precision"
                      strokeWidth={2}
                      dot={{ fill: "#3b82f6" }}
                    />
                    <Line
                      type="monotone"
                      dataKey="recall"
                      stroke="#22c55e"
                      name="Recall"
                      strokeWidth={2}
                      dot={{ fill: "#22c55e" }}
                    />
                    <Line
                      type="monotone"
                      dataKey="f1"
                      stroke="#8b5cf6"
                      name="F1 Score"
                      strokeWidth={2}
                      dot={{ fill: "#8b5cf6" }}
                    />
                  </LineChart>
                </ResponsiveContainer>
              </div>
            </CardContent>
          </Card>
        </TabsContent>
      </Tabs>
    </AppLayout>
  )
}
